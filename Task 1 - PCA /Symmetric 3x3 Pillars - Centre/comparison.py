import os
import zipfile
import glob
import numpy as np
import matplotlib.pyplot as plt
import tidy3d as td

# 1. Load and Process Tidy3D Data
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
k_air = (2 * np.pi * 1.0) / wl
z_sub_travel = 0.20
z_air_travel = 0.25  # field_center monitor offset above the pillar top

# Ensure Tidy3D data is extracted
if os.path.exists(ZIP_FILENAME) and not os.path.exists(CACHE_DIR):
    print(f"Extracting {ZIP_FILENAME} to {CACHE_DIR}...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_FILENAME, 'r') as zip_ref:
        zip_ref.extractall(CACHE_DIR)

print("Processing Tidy3D data...")

# Find all hdf5 files
all_files = glob.glob(os.path.join(CACHE_DIR, "*.hdf5"))

# Filter out the master batch metadata file
hdf5_files = [f for f in all_files if not f.endswith("batch.hdf5")]

tidy_data = []

for file_path in hdf5_files:
    # Safely load only the individual simulation data files
    sim_data = td.SimulationData.from_file(file_path)

    # Extract diameter and convert to nm to match RCWA
    pillar_struct = sim_data.simulation.structures[1]
    diameter_nm = (pillar_struct.geometry.radius * 2) * 1000

    # Real-space near field directly above the central pillar (x=0, y=0)
    ex_complex = complex(np.asarray(sim_data["field_center"].Ex.values).reshape(-1)[0])
    raw_phase = np.angle(ex_complex)

    # De-embed spatial phase and apply formalism calibration
    de_embedded_phase = raw_phase - (k_sub * z_sub_travel) - (k_air * z_air_travel) - (np.pi / 2)

    tidy_data.append((diameter_nm, de_embedded_phase))

# TIDY3D NORMALIZATION (No Unwrap)
tidy_data.sort(key=lambda x: x[0])
tidy_diams = np.array([x[0] for x in tidy_data])
tidy_phases_raw = np.array([x[1] for x in tidy_data])

# Subtract piston, then manually wrap to [-pi, pi]
tidy_phases_norm = tidy_phases_raw - tidy_phases_raw[0]
tidy_phases_norm = (tidy_phases_norm + np.pi) % (2 * np.pi) - np.pi


# 2. Load and Process RCWA Data
RCWA_FILENAME = "2026-04-14_Tidy3D_compare_library_pitch_225nm_h_680nm.npz"

print(f"Loading RCWA data from {RCWA_FILENAME}...")
rcwa_data = np.load(RCWA_FILENAME)

rcwa_diams = rcwa_data["widths"]
rcwa_phases_raw = rcwa_data["phase"]

# Subtract piston, then manually wrap to [-pi, pi] to match FDTD bounds
rcwa_phases_norm = rcwa_phases_raw - rcwa_phases_raw[0]
rcwa_phases_norm = (rcwa_phases_norm + np.pi) % (2 * np.pi) - np.pi


# 3. Plot Comparison
print("Generating comparison plot...")
plt.figure(figsize=(8, 6))
# --- Phase Plot ---
plt.plot(rcwa_diams, rcwa_phases_norm, 'o-', color='tab:blue', linewidth=2, markersize=6, label='RCWA Phase')
plt.plot(tidy_diams, tidy_phases_norm, 'x--', color='tab:orange', linewidth=2, markersize=10, label='FDTD Phase')
plt.ylabel('Relative Phase (radians)', fontsize=12)
plt.xlabel('Pillar Diameter (nm)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(loc='lower left')
plt.tight_layout()
plt.show()







