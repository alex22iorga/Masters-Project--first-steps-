import os
import zipfile
import glob
import numpy as np
import matplotlib.pyplot as plt
import tidy3d as td

# 1. LOAD & PROCESS Tidy3D DATA
ZIP_FILENAME = "batch_sweep_3pts.zip"
CACHE_DIR = "batch_sweep_cache"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
k_air = (2 * np.pi * 1.0) / wl
z_sub_travel = 0.20
z_air_travel = 0.25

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

    # Extract complex data and power
    t_complex = sim_data["T_diff"].amps.sel(orders_x=0, orders_y=0, polarization='p').values[0]
    power = np.abs(t_complex) ** 2
    raw_phase = np.angle(t_complex)

    # De-embed spatial phase and apply formalism calibration
    de_embedded_phase = raw_phase - (k_sub * z_sub_travel) - (k_air * z_air_travel) - (np.pi / 2)

    tidy_data.append((diameter_nm, de_embedded_phase, power))

# TIDY3D NORMALIZATION (No Unwrap)
tidy_data.sort(key=lambda x: x[0])
tidy_diams = np.array([x[0] for x in tidy_data])
tidy_phases_raw = np.array([x[1] for x in tidy_data])
tidy_trans = np.array([x[2] for x in tidy_data])

# Subtract piston, then manually wrap to [-pi, pi]
tidy_phases_norm = tidy_phases_raw - tidy_phases_raw[0]
tidy_phases_norm = (tidy_phases_norm + np.pi) % (2 * np.pi) - np.pi

# 2. LOAD & PROCESS RCWA DATA
# FFT
RCWA_FILENAME_FFT = "2026-04-14_Tidy3D_compare_library_pitch_225nm_h_680nm_FFT.npz"

print(f"Loading RCWA data from {RCWA_FILENAME_FFT}...")
rcwa_data_FFT = np.load(RCWA_FILENAME_FFT)

rcwa_diams_FFT = rcwa_data_FFT["widths"]
rcwa_trans_FFT = rcwa_data_FFT["transmittance"]
rcwa_phases_raw_FFT = rcwa_data_FFT["phase"]

# Subtract piston, then manually wrap to [-pi, pi] to match FDTD bounds
rcwa_phases_norm_FFT = rcwa_phases_raw_FFT - rcwa_phases_raw_FFT[0]
rcwa_phases_norm_FFT = (rcwa_phases_norm_FFT + np.pi) % (2 * np.pi) - np.pi




# 2. LOAD & PROCESS RCWA DATA
# Jones
RCWA_FILENAME_Jones = "2026-04-14_Tidy3D_compare_library_pitch_225nm_h_680nm_Jones.npz"

print(f"Loading RCWA data from {RCWA_FILENAME_Jones}...")
rcwa_data_Jones = np.load(RCWA_FILENAME_Jones)

rcwa_diams_Jones = rcwa_data_Jones["widths"]
rcwa_trans_Jones = rcwa_data_Jones["transmittance"]
rcwa_phases_raw_Jones = rcwa_data_Jones["phase"]

# Subtract piston, then manually wrap to [-pi, pi] to match FDTD bounds
rcwa_phases_norm_Jones = rcwa_phases_raw_Jones - rcwa_phases_raw_Jones[0]
rcwa_phases_norm_Jones = (rcwa_phases_norm_Jones + np.pi) % (2 * np.pi) - np.pi




# 3. PLOT COMPARISON
print("Generating comparison plot...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

# --- Transmittance Plot ---
ax1.plot(rcwa_diams_FFT, rcwa_trans_FFT, 'o-', color='tab:blue', linewidth=2, markersize=6, label='RCWA (FFT)')
ax1.plot(rcwa_diams_Jones, rcwa_trans_Jones, 'o-', color='tab:green', linewidth=2, markersize=6, label='RCWA (Jones)')
ax1.plot(tidy_diams, tidy_trans, 'x--', color='tab:orange', linewidth=2, markersize=10, label='FDTD (Tidy3D API)')
ax1.set_ylabel('Transmittance', fontsize=12)
ax1.set_ylim(0, 1.05)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='lower right')
ax1.set_title('Cross-Solver Unit Cell Validation (API Batch Sweep)', fontsize=14)

# --- Phase Plot ---
ax2.plot(rcwa_diams_FFT, rcwa_phases_norm_FFT, 'o-', color='tab:blue', linewidth=2, markersize=6, label='RCWA Phase (FFT)')
ax2.plot(rcwa_diams_Jones, rcwa_phases_norm_Jones, 'o-', color='tab:green', linewidth=2, markersize=6, label='RCWA Phase (Jones)')
ax2.plot(tidy_diams, tidy_phases_norm, 'x--', color='tab:orange', linewidth=2, markersize=10, label='FDTD Phase')
ax2.set_ylabel('Relative Phase (radians)', fontsize=12)
ax2.set_xlabel('Pillar Diameter (nm)', fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='lower left')

fig.tight_layout()
plt.show()