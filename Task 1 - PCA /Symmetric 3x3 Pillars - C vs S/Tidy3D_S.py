import os
import zipfile
import glob
import numpy as np
import tidy3d as td
import tidy3d.web as web

# 1. Simulation Builder Function - 3x3 Pillar Tidy3D Simulation
def build_sim(diameter, n_array=3):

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
            geometry=td.Cylinder(center=(x, y, h / 2), radius=diameter / 2, length=h),
            medium=mat_tio2
        )
        for x in offsets
        for y in offsets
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
        symmetry=(-1, 1, 0)  # 4x Cost Reduction
    )

    return sim


if __name__ == "__main__":
    # 2. Define the Sweep
    diameters_um = [0.07, 0.09, 0.11, 0.13, 0.15, 0.17]
    
    print(f"Building {len(diameters_um)} simulations for batch...")
    # Create a dictionary of simulations mapped to their task names
    sims = {f"D_{int(d * 1000)}": build_sim(d) for d in diameters_um}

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
    DATA_DIR = "batch_sweep_data"

    print("\nSubmitting batch to Tidy3D Cloud...")
    batch = web.Batch(simulations=sims, verbose=True)

    # This automatically uploads, runs in parallel, and downloads HDF5 files to DATA_DIR
    batch_results = batch.run(path_dir=DATA_DIR)


    # 5. Archive the Data
    ZIP_FILENAME = "batch_sweep_3x3matrix_S.zip"
    print(f"\nArchiving downloaded files into {ZIP_FILENAME}...")

    with zipfile.ZipFile(ZIP_FILENAME, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in glob.glob(os.path.join(DATA_DIR, "*.hdf5")):
            # Write just the file, ignoring the folder structure inside the zip
            zipf.write(file_path, os.path.basename(file_path))

    print("\nâœ… Sweep execution, download, and archiving complete!")