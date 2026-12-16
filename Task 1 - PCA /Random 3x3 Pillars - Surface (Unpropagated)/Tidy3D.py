import os
import csv
import zipfile
import glob
import numpy as np
import tidy3d as td
import tidy3d.web as web
from scipy.stats.qmc import LatinHypercube
from itertools import product


# 0. Latin Hypercube Sampling (LHS) Function
def lhs_sample(n_samples, n_dimensions, lower_bound, upper_bound, seed, symmetric=False):
    if symmetric == True:
        # All diamteters are the same
        sampler = LatinHypercube(d=1, seed=seed, optimization="random-cd")
        unit_samples = sampler.random(n=n_samples)
        scaled_samples = lower_bound + (upper_bound - lower_bound) * unit_samples
        scaled_samples = np.repeat(scaled_samples, n_dimensions, axis=1)
        return scaled_samples
    
    else:
        """
        Generate Latin Hypercube Samples within specified bounds.

        Parameters:
        - n_samples: Number of samples to generate.
        - n_dimensions: Number of dimensions (parameters).
        - lower_bound, upper_bound: (min, max) for the diameters (same for all 9 dimensions).

        Returns:
        - samples: Array of shape (n_samples, n_dimensions) with sampled values.
        """
        # Create a Latin Hypercube sampler
        sampler = LatinHypercube(d=n_dimensions, seed=seed, optimization="random-cd")
    
        # Generate samples in the unit hypercube [0, 1]^d
        unit_samples = sampler.random(n=n_samples)
    
        # Scale samples to the specified bounds
        scaled_samples = np.zeros_like(unit_samples)
        for i in range(n_dimensions):
            min_val = lower_bound
            max_val = upper_bound
            scaled_samples[:, i] = min_val + (max_val - min_val) * unit_samples[:, i]
    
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
    # 2. Get the Diameters from LHS
    diameters_list = lhs_sample(n_samples=10, n_dimensions=9, lower_bound=0.07, upper_bound=0.17, seed=42, symmetric=False)
    
    # Create a dictionary of simulations mapped to their task names
    diameters_um = [tuple(d) for d in diameters_list]  # Convert to list of tuples for immutability
    sims = {f"sample_{i:03d}": build_sim(d) for i, d in enumerate(diameters_um)}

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

    # 4. Submit Batch and Download Data
    DATA_DIR = "unpropagated_batch_sweep_data"

    print("\nSubmitting batch to Tidy3D Cloud...")
    batch = web.Batch(simulations=sims, verbose=True)

    # This automatically uploads, runs in parallel, and downloads HDF5 files to DATA_DIR
    batch_results = batch.run(path_dir=DATA_DIR)

    # Save the 9 pillar diameters (um) for each simulation, keyed by task name
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "diameters.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", *[f"pillar_{i}" for i in range(9)]])
        for name, d in zip(sims.keys(), diameters_um):
            writer.writerow([name, *d])


    # 5. Archive the Data
    ZIP_FILENAME = "unpropagated_batch_sweep_3x3matrix.zip"
    print(f"\nArchiving downloaded files into {ZIP_FILENAME}...")

    with zipfile.ZipFile(ZIP_FILENAME, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in glob.glob(os.path.join(DATA_DIR, "*.hdf5")) + [os.path.join(DATA_DIR, "diameters.csv")]:
            # Write just the file, ignoring the folder structure inside the zip
            zipf.write(file_path, os.path.basename(file_path))

    print("\nâœ… Sweep execution, download, and archiving complete!")