import os
import zipfile
import glob
import numpy as np
import tidy3d as td
import tidy3d.web as web


# 1. SIMULATION BUILDER FUNCTION
def build_sim(diameter):
    """Generates a complete Tidy3D simulation for a given TiO2 pillar diameter."""

    # --- PHYSICAL PARAMETERS ---
    wl = 0.49355
    freq0 = td.C_0 / wl
    pitch = 0.225 
    h = 0.680

    z_sub_injection = -0.20
    z_mon_R = -0.40
    z_mon_T = 0.93

    # --- MATERIALS ---
    n_sub = 1.4759
    n_tio2 = 2.46 + 0.00257j

    mat_sub = td.Medium(permittivity=n_sub ** 2)
    mat_tio2 = td.Medium.from_nk(
        n=np.real(n_tio2),
        k=np.imag(n_tio2),
        freq=freq0
    )

    # --- STRUCTURES ---
    substrate = td.Structure(
        geometry=td.Box.from_bounds(rmin=(-10, -10, -10), rmax=(10, 10, 0)),
        medium=mat_sub
    )
    pillar = td.Structure(
        geometry=td.Cylinder(center=(0, 0, h / 2), radius=diameter / 2, length=h),
        medium=mat_tio2
    )

    # --- SOURCE ---
    pulse = td.GaussianPulse(freq0=freq0, fwidth=freq0 / 10)
    source = td.PlaneWave(
        source_time=pulse,
        size=(td.inf, td.inf, 0),
        center=(0, 0, z_sub_injection),
        direction="+",
        pol_angle=0
    )
    
    # --- MONITORS ---
    mon_T_flux = td.FluxMonitor(center=(0, 0, z_mon_T), size=(td.inf, td.inf, 0), freqs=[freq0], name="T_flux",
                                normal_dir="+")
    mon_T_diff = td.DiffractionMonitor(center=(0, 0, z_mon_T), size=(td.inf, td.inf, 0), freqs=[freq0], name="T_diff",
                                       normal_dir="+")

    mon_R_flux = td.FluxMonitor(center=(0, 0, z_mon_R), size=(td.inf, td.inf, 0), freqs=[freq0], name="R_flux",
                                normal_dir="-")
    mon_R_diff = td.DiffractionMonitor(center=(0, 0, z_mon_R), size=(td.inf, td.inf, 0), freqs=[freq0], name="R_diff",
                                       normal_dir="-")

    # --- SIMULATION SETUP ---
    boundary_spec = td.BoundarySpec(
        x=td.Boundary.periodic(),
        y=td.Boundary.periodic(),
        z=td.Boundary.pml()
    )

    sim = td.Simulation(
        center=(0, 0, h / 2),
        size=(pitch, pitch, 2.0),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=20, wavelength=wl),
        structures=[substrate, pillar],
        sources=[source],
        monitors=[mon_T_flux, mon_T_diff, mon_R_flux, mon_R_diff],
        run_time=2e-13,
        boundary_spec=boundary_spec,
        symmetry=(-1, 1, 0)  # 4x Cost Reduction
    )

    return sim


if __name__ == "__main__":
    # 2. DEFINE THE SWEEP: 
    # diameters_um = [0.070, 0.120, 0.170] # 3 points to minimize token usage (70nm, 120nm, 170nm)
    diameters_um = [0.070, 0.080, 0.090, 0.100, 0.110, 0.120, 0.130, 0.140, 0.150, 0.160, 0.170]

    print(f"Building {len(diameters_um)} simulations for batch...")
    # Create a dictionary of simulations mapped to their task names
    sims = {f"D_{int(d * 1000)}": build_sim(d) for d in diameters_um}

    # 3. COST SAFETY CHECK
    # Check the cost of just the first simulation as a baseline proxy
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

    # 4. SUBMIT BATCH & DOWNLOAD DATA
    DATA_DIR = "batch_sweep_data"

    print("\nSubmitting batch to Tidy3D Cloud...")
    batch = web.Batch(simulations=sims, verbose=True)

    # This automatically uploads, runs in parallel, and downloads HDF5 files to DATA_DIR
    batch_results = batch.run(path_dir=DATA_DIR)

    # 5. ARCHIVE THE DATA
    ZIP_FILENAME = "batch_sweep_3pts.zip"
    print(f"\nArchiving downloaded files into {ZIP_FILENAME}...")

    with zipfile.ZipFile(ZIP_FILENAME, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in glob.glob(os.path.join(DATA_DIR, "*.hdf5")):
            # Write just the file, ignoring the folder structure inside the zip
            zipf.write(file_path, os.path.basename(file_path))

    print("\nâœ… Sweep execution, download, and archiving complete!")