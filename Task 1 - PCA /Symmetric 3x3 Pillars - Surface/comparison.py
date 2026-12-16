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
z_sub_travel_up = 0.20  # Source (-0.20) to Interface (0.0)
z_air_travel_up = 0.25  # Interface (0.0) to Monitor (0.25)
z_sub_travel_down = 0.60  # Total round-trip distance in substrate for reflection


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

    # Extract the full 2D complex field maps (z, f are singleton dims)
    ex_complex_up = sim_data["field_up"].Ex.values[:, :, 0, 0]
    ex_complex_down = sim_data["field_down"].Ex.values[:, :, 0, 0]

    # Extract the raw phases from the complex fields, per pixel
    raw_phase_up = np.angle(ex_complex_up)
    raw_phase_down = np.angle(ex_complex_down)

    # De-embed spatial phase and apply formalism calibration
    de_embedded_phase_up = raw_phase_up - (k_sub * z_sub_travel_up) - (k_air * z_air_travel_up) - (np.pi / 2)
    de_embedded_phase_down = raw_phase_down - (k_sub * z_sub_travel_down) - (np.pi / 2)

    tidy_data.append((diameter_nm, de_embedded_phase_up, de_embedded_phase_down))

# TIDY3D NORMALIZATION (No Unwrap)
tidy_data.sort(key=lambda x: x[0])
tidy_diams = np.array([x[0] for x in tidy_data])
tidy_phases_raw_up = np.stack([x[1] for x in tidy_data])    # shape: (n_diam, nx, ny)
tidy_phases_raw_down = np.stack([x[2] for x in tidy_data])  # shape: (n_diam, nx, ny)

# Subtract piston (per-pixel), then manually wrap to [-pi, pi]
tidy_phases_norm_up = tidy_phases_raw_up - tidy_phases_raw_up[0]
tidy_phases_norm_up = (tidy_phases_norm_up + np.pi) % (2 * np.pi) - np.pi

tidy_phases_norm_down = tidy_phases_raw_down - tidy_phases_raw_down[0]
tidy_phases_norm_down = (tidy_phases_norm_down + np.pi) % (2 * np.pi) - np.pi


# 2. Check Phase Matrix for a few diameters

# Plot three different diameters side-by-side
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
indices_to_plot = [0, 3, 5]  # 70nm, 130nm, and 170nm


# Grab the spatial coordinates from the last processed file
x_coords_up = sim_data["field_up"].Ex.coords['x'].values
y_coords_up = sim_data["field_up"].Ex.coords['y'].values
extent_up = [x_coords_up[0], x_coords_up[-1], y_coords_up[0], y_coords_up[-1]]


for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(
        tidy_phases_norm_up[idx].T, 
        extent=extent_up, 
        cmap="twilight_shifted", 
        origin="lower",
        vmin=-np.pi, 
        vmax=np.pi
    )
    ax.set_title(f"Diameter: {tidy_diams[idx]} nm")
    ax.set_xlabel(r"X ($\mu$m)")
    ax.set_ylabel(r"Y ($\mu$m)")

# Add a single shared colorbar
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-np.pi, 0, np.pi])
cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])
plt.show()


# 3. Extract the value at the exact centre of the central pillar (x=0, y=0)
# so it can be compared directly against the point-monitor result from
# "Symmetric 3x3 Pillars - Centre".
ix0 = np.argmin(np.abs(x_coords_up))
iy0 = np.argmin(np.abs(y_coords_up))
print(f"Centre pixel located at x={x_coords_up[ix0]:.5f} um, y={y_coords_up[iy0]:.5f} um")

# Raw (un-normalized) de-embedded phase at the centre pixel, per diameter
tidy_phases_centre_up_raw = tidy_phases_raw_up[:, ix0, iy0]

# Apply the SAME piston subtraction + wrap convention used in the Centre comparison.py
tidy_phases_centre_up_norm = tidy_phases_centre_up_raw - tidy_phases_centre_up_raw[0]
tidy_phases_centre_up_norm = (tidy_phases_centre_up_norm + np.pi) % (2 * np.pi) - np.pi

print("\nDiameter (nm) | Centre-pixel de-embedded phase (rad, normalized)")
for d, p in zip(tidy_diams, tidy_phases_centre_up_norm):
    print(f"{d:>13.1f} | {p:>10.4f}")

plt.figure(figsize=(7, 5))
plt.plot(tidy_diams, tidy_phases_centre_up_norm, 'x--', color='tab:orange',
          linewidth=2, markersize=10, label='Surface sim, centre pixel')
plt.ylabel('Relative Phase (radians)', fontsize=12)
plt.xlabel('Pillar Diameter (nm)', fontsize=12)
plt.title('Centre-of-pillar phase, extracted from Surface field map')
plt.grid(True, alpha=0.3)
plt.legend(loc='lower left')
plt.tight_layout()
plt.show()


x_coords_down = sim_data["field_down"].Ex.coords['x'].values
y_coords_down = sim_data["field_down"].Ex.coords['y'].values
extent_down = [x_coords_down[0], x_coords_down[-1], y_coords_down[0], y_coords_down[-1]]

# Plot three different diameters side-by-side
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
indices_to_plot = [0, 3, 5]  # 70nm, 130nm, and 170nm

for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(
        tidy_phases_norm_down[idx].T, 
        extent=extent_down, 
        cmap="twilight_shifted", 
        origin="lower",
        vmin=-np.pi, 
        vmax=np.pi
    )
    ax.set_title(f"Diameter: {tidy_diams[idx]} nm")
    ax.set_xlabel(r"X ($\mu$m)")
    ax.set_ylabel(r"Y ($\mu$m)")
    
# Add a single shared colorbar
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-np.pi, 0, np.pi])
cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])
plt.show()