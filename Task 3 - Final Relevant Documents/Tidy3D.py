import os
import csv
import json
import zipfile
import glob
import numpy as np
import tidy3d as td
import tidy3d.web as web
from scipy.stats.qmc import LatinHypercube
from itertools import product
from scipy.stats import qmc


# 0.Sobol Sampling Function
def sobol_sample(n_samples, n_dimensions, lower_bound, upper_bound, step, seed,
                  symmetric=False, num_already_generated=0):
    n_levels = round((upper_bound - lower_bound) / step) + 1  # e.g. 11 for 0.07..0.17 step 0.01
    decimals = max(0, int(round(-np.log10(step))))

    def snap_to_grid(unit_samples):
        # Map [0,1) -> {0, 1, ..., n_levels-1} as evenly as possible, then to actual values
        indices = np.floor(unit_samples * n_levels).astype(int)
        indices = np.clip(indices, 0, n_levels - 1)
        return np.round(lower_bound + indices * step, decimals)

    d = 1 if symmetric else n_dimensions

    # A Sobol sampler continues its low-discrepancy sequence across calls to
    # .random() as long as it keeps generating from where it left off. The
    # caller passes how many points are already recorded in diameters.csv
    # (the actual source of truth for what's been simulated) so a fresh
    # sampler can be fast-forwarded to that point before drawing more.
    sampler = qmc.Sobol(d=d, seed=seed)
    if num_already_generated:
        sampler.fast_forward(num_already_generated)

    unit_samples = sampler.random(n=n_samples)

    scaled_samples = snap_to_grid(unit_samples)
    if symmetric:
        scaled_samples = np.repeat(scaled_samples, n_dimensions, axis=1)
    return scaled_samples


# 1. Simulation Builder Function - 3x3 Pillar Tidy3D Simulation
def build_sim(diameters, n_array=3):

    # Physical Parameters
    wl = 0.49355
    freq0 = td.C_0 / wl
    pitch = 0.225 
    h = 0.680
    z_sub_injection = -0.20
    z_field_offset_up = 0.25  # distance above the pillar top for the field monitor up
    z_field_offset_down = - 0.20  # distance below the source for the field monitor down
    z_mon_field_up = h + z_field_offset_up
    z_mon_field_down = z_sub_injection + z_field_offset_down
    
    # Materials
    n_sub = 1.4759
    n_tio2 = 2.46 + 0.00257j
    mat_sub = td.Medium(permittivity=n_sub ** 2)
    mat_tio2 = td.Medium.from_nk(
        n=np.real(n_tio2),
        k=np.imag(n_tio2),
        freq=freq0
    )


    # Structures
    substrate = td.Structure(
        geometry=td.Box.from_bounds(rmin=(-10, -10, -10), rmax=(10, 10, 0)),
        medium=mat_sub
    )
    offsets = (np.arange(n_array) - (n_array - 1) / 2) * pitch
    pillars = [
    td.Structure(
        geometry=td.Cylinder(center=(x, y, h / 2), radius=d / 2, length=h),
        medium=mat_tio2,
    )
    for (x, y), d in zip(product(offsets, offsets), diameters)
]

    # Source
    pulse = td.GaussianPulse(freq0=freq0, fwidth=freq0 / 10)
    source = td.PlaneWave(
        source_time=pulse,
        size=(td.inf, td.inf, 0),
        center=(0, 0, z_sub_injection),
        direction="+",
        pol_angle=0
    )

    # Point Field Monitor directly above the central pillar
    mon_field_up = td.FieldMonitor(
        center=(0, 0, z_mon_field_up), size=(td.inf, td.inf, 0), freqs=[freq0], name="field_up"
    )
    mon_field_down = td.FieldMonitor(
        center=(0, 0, z_mon_field_down), size=(td.inf, td.inf, 0), freqs=[freq0], name="field_down"
    )


    # Simulation Setup
    boundary_spec = td.BoundarySpec(
        x=td.Boundary.periodic(),
        y=td.Boundary.periodic(),
        z=td.Boundary.pml()
    )

    # Force a fixed x/y grid step across the unit cell so every diameter in the
    # sweep shares the same field-monitor shape.
    dl_fixed_xy = 0.01
    grid_override = td.MeshOverrideStructure(
        geometry=td.Box(center=(0, 0, h / 2), size=(n_array * pitch, n_array * pitch, td.inf)),
        dl=(dl_fixed_xy, dl_fixed_xy, None)
    )

    sim = td.Simulation(
        center=(0, 0, h / 2),
        size=(n_array * pitch, n_array * pitch, 2.4),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=20, wavelength=wl, override_structures=[grid_override]),
        structures=[substrate, *pillars],
        sources=[source],
        monitors=[mon_field_up, mon_field_down],
        run_time=5e-13,
        boundary_spec=boundary_spec,
        symmetry=(0, 0, 0)  # No mirror symmetry
    )

    return sim


if __name__ == "__main__":
    DATA_DIR = "batch_sweep_data"
    CSV_PATH = os.path.join(DATA_DIR, "diameters.csv")
    CONFIG_PATH = os.path.join(DATA_DIR, "sobol_config.json")

    # 2. Draw new Sobol samples. Rerunning this script draws N_SAMPLES *additional*
    # samples that continue the same Sobol sequence, picking up from wherever
    # diameters.csv (the source of truth for what's actually been simulated)
    # left off. Progress is never tracked separately from that CSV, so a failed
    # cost check or batch run can't silently burn through Sobol points with
    # nothing to show for them.
    N_SAMPLES = 4096
    SEED = 42
    N_DIMENSIONS = 9
    SYMMETRIC = False

    # Static sampler identity (seed/dimensions/symmetry) — written once and
    # checked on every later run, so a config change can't silently desync
    # from a sequence that was already partly drawn under the old config.
    run_config = {"seed": SEED, "n_dimensions": N_DIMENSIONS, "symmetric": SYMMETRIC}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            saved_config = json.load(f)
        assert saved_config == run_config, (
            f"Sobol config changed since the first run: saved={saved_config}, current={run_config}. "
            "Use a fresh DATA_DIR or restore the original config."
        )
    else:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(CONFIG_PATH, "w") as f:
            json.dump(run_config, f, indent=2)

    # Number of samples already recorded (and thus already simulated) in the CSV
    existing_rows = 0
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH) as f:
            existing_rows = max(0, sum(1 for _ in f) - 1)  # minus header

    diameters_list = sobol_sample(
        n_samples=N_SAMPLES,
        n_dimensions=N_DIMENSIONS,
        lower_bound=0.07,
        upper_bound=0.17,
        step=0.01,
        seed=SEED,
        symmetric=SYMMETRIC,
        num_already_generated=existing_rows,
    )

    diameters_um = [tuple(d) for d in diameters_list]  # Convert to list of tuples for immutability

    n_unique = len(set(diameters_um))
    if n_unique != len(diameters_um):
        raise ValueError(
            f"Found {len(diameters_um) - n_unique} duplicate diameter sets in this batch — check sampler state."
        )

    # Create a dictionary of simulations mapped to their task names
    sims = {
        f"sample_{i:03d}": build_sim(d)
        for i, d in zip(range(existing_rows, existing_rows + len(diameters_um)), diameters_um)
    }

    # 3. Cost Safety Check (Check the cost of just the first simulation as a baseline proxy)
    sample_key = list(sims.keys())[0]
    sample_job = web.Job(simulation=sims[sample_key], task_name="cost_proxy")
    single_cost = web.estimate_cost(sample_job.task_id)

    total_estimated_cost = single_cost * len(diameters_um)

    print("-" * 40)
    print(f"Estimated FlexCredit Cost (Per Sim): {single_cost:.4f}")
    print(f"Total Estimated Batch Cost:          {total_estimated_cost:.4f}")
    print("-" * 40)

    # Dynamic limit: 0.03 credits per simulation
    cost_limit = 0.03 * len(diameters_um)
    if total_estimated_cost > cost_limit:
        raise ValueError(
            f"ABORTING: Estimated batch cost ({total_estimated_cost:.4f} FlexCredits) "
            f"exceeds the safety threshold of {cost_limit}."
        )

    print("\nSubmitting batch to Tidy3D Cloud...")
    batch = web.Batch(simulations=sims, verbose=True)

    # This automatically uploads, runs in parallel, and downloads HDF5 files to DATA_DIR
    batch_results = batch.run(path_dir=DATA_DIR)

    # Save the 9 pillar diameters (um) for each new simulation, keyed by task name.
    # Append rather than overwrite so earlier runs' rows are preserved.
    os.makedirs(DATA_DIR, exist_ok=True)
    write_header = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["sample", *[f"pillar_{i}" for i in range(9)]])
        for name, d in zip(sims.keys(), diameters_um):
            writer.writerow([name, *d])

    # 5. Archive the Data (re-archives everything so far: earlier + new HDF5s and the updated CSV)
    ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
    print(f"\nArchiving downloaded files into {ZIP_FILENAME}...")

    with zipfile.ZipFile(ZIP_FILENAME, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in glob.glob(os.path.join(DATA_DIR, "*.hdf5")) + [CSV_PATH]:
            # Write just the file, ignoring the folder structure inside the zip
            zipf.write(file_path, os.path.basename(file_path))

    print("\nâœ… Sweep execution, download, and archiving complete!")