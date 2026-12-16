import os
import zipfile
import glob
import numpy as np
import matplotlib.pyplot as plt
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator
import jax.numpy as jnp
from scipy.optimize import minimize
import jax
jax.config.update("jax_enable_x64", True)   # must be set before any JAX tracing/JIT below
import tidy3d.web as web
from Tidy3D import build_sim
from LPA import build_isolated_pillar_solver, build_stairstep_field, propagate_to_monitors
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, KFold


# 1. Load and Process Tidy3D Data
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)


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

    # Extract all 9 pillar diameters and convert to nm
    pillar_diams_nm = np.array([
        s.geometry.radius * 2 * 1000 for s in sim_data.simulation.structures[1:10]
    ])

    # Extract the full 2D complex field maps (z, f are singleton dims)
    ex_complex_up = sim_data["field_up"].Ex.values[:, :, 0, 0]
    ex_complex_down = sim_data["field_down"].Ex.values[:, :, 0, 0]

    # De-embed spatial phase and formalism calibration as a complex rotation.
    up_correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    down_correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    field_deembedded_up = ex_complex_up * up_correction
    field_deembedded_down = ex_complex_down * down_correction

    tidy_data.append((pillar_diams_nm, field_deembedded_up, field_deembedded_down))

# TIDY3D NORMALISATION (complex-valued, wrap-free)
# Sort by mean diameter purely for a reproducible ordering across runs
tidy_data.sort(key=lambda x: x[0].mean())
tidy_diams_nm = np.stack([x[0] for x in tidy_data])     # shape: (n_diam, 9), same sorted order as below
tidy_fields_up = np.stack([x[1] for x in tidy_data])    # shape: (n_diam, nx, ny), complex
tidy_fields_down = np.stack([x[2] for x in tidy_data])  # shape: (n_diam, nx, ny), complex


# 2. Check Phase Matrix for a few diameters
# Phase is extracted here only for visualization
tidy_phases_norm_up = np.angle(tidy_fields_up)
tidy_phases_norm_down = np.angle(tidy_fields_down)


# Plot three different diameters side-by-side
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
indices_to_plot = [0, 30, 80]  # arbitrary sample indices (post mean-diameter sort)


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
    ax.set_title(f"Sample {idx}")
    ax.set_xlabel(r"X ($\mu$m)")
    ax.set_ylabel(r"Y ($\mu$m)")

# Add a single shared colorbar
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-np.pi, 0, np.pi])
cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])
plt.show()


x_coords_down = sim_data["field_down"].Ex.coords['x'].values
y_coords_down = sim_data["field_down"].Ex.coords['y'].values
extent_down = [x_coords_down[0], x_coords_down[-1], y_coords_down[0], y_coords_down[-1]]

# Plot three different diameters side-by-side
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
indices_to_plot = [0, 30, 80]  # arbitrary sample indices (post mean-diameter sort)

for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(
        tidy_phases_norm_down[idx].T,
        extent=extent_down,
        cmap="twilight_shifted",
        origin="lower",
        vmin=-np.pi,
        vmax=np.pi
    )
    ax.set_title(f"Sample {idx}")
    ax.set_xlabel(r"X ($\mu$m)")
    ax.set_ylabel(r"Y ($\mu$m)")

# Add a single shared colorbar
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-np.pi, 0, np.pi])
cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])
plt.show()



# 3. Load and Process LPA Data
LPA_FILENAME = "LPA_3x3_predicted_fields.npz"
lpa_data = np.load(LPA_FILENAME)
lpa_diams_nm = lpa_data["diameters_nm"]          # (n_lpa, 9)
lpa_field_up = lpa_data["field_up"]              # (n_lpa, nx_lpa, ny_lpa), complex
lpa_field_down = lpa_data["field_down"]          # (n_lpa, nx_lpa, ny_lpa), complex
lpa_x_um = lpa_data["x_nm"] / 1000.0             # LPA grid is in nm; Tidy3D coords are in um
lpa_y_um = lpa_data["y_nm"] / 1000.0


def regrid_complex_to(field, x_src, y_src, x_dst, y_dst):
    """Bilinearly interpolates a complex 2D field from (x_src, y_src) onto
    the (x_dst, y_dst) target grid, real and imaginary parts separately."""
    interp_re = RegularGridInterpolator((x_src, y_src), np.real(field), bounds_error=False, fill_value=0.0)
    interp_im = RegularGridInterpolator((x_src, y_src), np.imag(field), bounds_error=False, fill_value=0.0)
    Xd, Yd = np.meshgrid(x_dst, y_dst, indexing="ij")
    pts = np.stack([Xd.ravel(), Yd.ravel()], axis=-1)
    return (interp_re(pts) + 1j * interp_im(pts)).reshape(Xd.shape)


def match_lpa_sample(diam_nm, tol_nm=1.0):
    """Finds the LPA sample whose 9 diameters best match this Tidy3D sample."""
    dists = np.linalg.norm(lpa_diams_nm - diam_nm[None, :], axis=1)
    best = int(np.argmin(dists))
    if dists[best] > tol_nm:
        print(f"WARNING: nearest LPA sample is {dists[best]:.3f}nm away in diameter-space "
              f"(no exact match found)")
    return best


# Regrid LPA field into the shape of the Tidy3D Matrix
n_diam = tidy_fields_up.shape[0]
reference_fields_up = np.empty_like(tidy_fields_up)
reference_fields_down = np.empty_like(tidy_fields_down)

for i in range(n_diam):
    lpa_idx = match_lpa_sample(tidy_diams_nm[i])
    reference_fields_up[i] = regrid_complex_to(
        lpa_field_up[lpa_idx], lpa_x_um, lpa_y_um, x_coords_up, y_coords_up
    )
    reference_fields_down[i] = regrid_complex_to(
        lpa_field_down[lpa_idx], lpa_x_um, lpa_y_um, x_coords_down, y_coords_down
    )


# Scale/Normalise the Amplitudes of the 2 Models (alpha*amplitude(LPA) is similar to amplitude(Tidy3D))
def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)  # min |alpha*ref - tgt|

alpha_up = fit_global_scale(reference_fields_up, tidy_fields_up)
alpha_down = fit_global_scale(reference_fields_down, tidy_fields_down)
print(f"Global reference scale fit: up alpha={alpha_up:.4g} (|.|={abs(alpha_up):.4g}, "
      f"angle={np.angle(alpha_up):.4f} rad), down alpha={alpha_down:.4g} "
      f"(|.|={abs(alpha_down):.4g}, angle={np.angle(alpha_down):.4f} rad)")

reference_fields_up = reference_fields_up * alpha_up
reference_fields_down = reference_fields_down * alpha_down


# Redundancy (residual) matrix: Tidy3D - LPA
residual_fields_up = tidy_fields_up - reference_fields_up
residual_fields_down = tidy_fields_down - reference_fields_down


# 4. Sanity Check: Direct phase comparison: Tidy3D vs. the alpha-scaled LPA/RCWA reference
# Wrapping the raw difference through exp(1j*.) keeps it in (-pi, pi] instead
# of jumping by 2*pi at the branch cut, so a genuine constant offset shows up
# as a uniform color rather than sawtooth noise.
for idx in indices_to_plot:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120)
    for row, (tidy_f, ref_f, extent, label) in enumerate([
        (tidy_fields_up[idx], reference_fields_up[idx], extent_up, "Up"),
        (tidy_fields_down[idx], reference_fields_down[idx], extent_down, "Down"),
    ]):
        phase_tidy = np.angle(tidy_f)
        phase_ref = np.angle(ref_f)
        phase_diff = np.angle(np.exp(1j * (phase_tidy - phase_ref)))

        im0 = axes[row, 0].imshow(phase_tidy.T, extent=extent, cmap="twilight_shifted", origin="lower", vmin=-np.pi, vmax=np.pi)
        axes[row, 0].set_title(f"{label} - Tidy3D Phase")
        fig.colorbar(im0, ax=axes[row, 0])

        im1 = axes[row, 1].imshow(phase_ref.T, extent=extent, cmap="twilight_shifted", origin="lower", vmin=-np.pi, vmax=np.pi)
        axes[row, 1].set_title(f"{label} - LPA (scaled) Phase")
        fig.colorbar(im1, ax=axes[row, 1])

        im2 = axes[row, 2].imshow(phase_diff.T, extent=extent, cmap="RdBu_r", origin="lower", vmin=-np.pi, vmax=np.pi)
        axes[row, 2].set_title(f"{label} - Phase Difference (Tidy3D - LPA)")
        fig.colorbar(im2, ax=axes[row, 2])

        print(f"Sample {idx} [{label}]: mean phase diff = {phase_diff.mean():.4f} rad, "
              f"std = {phase_diff.std():.4f} rad")

    fig.suptitle(f"Sample {idx}: Tidy3D vs LPA phase comparison")
    plt.tight_layout()
    plt.show()


# 5. Crop to the LPA-covered region before building the PCA input.
# The Tidy3D field-monitor window is marginally larger than the LPA window.
def crop_to_bounds(x, y, field):
    x_mask = (x >= lpa_x_um.min()) & (x <= lpa_x_um.max())
    y_mask = (y >= lpa_y_um.min()) & (y <= lpa_y_um.max())
    return x[x_mask], y[y_mask], field[:, x_mask][:, :, y_mask]

_, _, tidy_fields_up = crop_to_bounds(x_coords_up, y_coords_up, tidy_fields_up)
x_coords_up, y_coords_up, reference_fields_up = crop_to_bounds(x_coords_up, y_coords_up, reference_fields_up)
_, _, tidy_fields_down = crop_to_bounds(x_coords_down, y_coords_down, tidy_fields_down)
x_coords_down, y_coords_down, reference_fields_down = crop_to_bounds(x_coords_down, y_coords_down, reference_fields_down)
extent_up = [x_coords_up[0], x_coords_up[-1], y_coords_up[0], y_coords_up[-1]]
extent_down = [x_coords_down[0], x_coords_down[-1], y_coords_down[0], y_coords_down[-1]]
residual_fields_up = tidy_fields_up - reference_fields_up
residual_fields_down = tidy_fields_down - reference_fields_down
print(f"Cropped fields to LPA bounds: up {tidy_fields_up.shape[1:]}, down {tidy_fields_down.shape[1:]}")


# Sanity check: re-run the exact part-4 comparison on the cropped grid
for idx in indices_to_plot:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120)
    for row, (tidy_f, ref_f, extent, label) in enumerate([
        (tidy_fields_up[idx], reference_fields_up[idx], extent_up, "Up"),
        (tidy_fields_down[idx], reference_fields_down[idx], extent_down, "Down"),
    ]):
        phase_tidy = np.angle(tidy_f)
        phase_ref = np.angle(ref_f)
        phase_diff = np.angle(np.exp(1j * (phase_tidy - phase_ref)))

        im0 = axes[row, 0].imshow(phase_tidy.T, extent=extent, cmap="twilight_shifted", origin="lower", vmin=-np.pi, vmax=np.pi)
        axes[row, 0].set_title(f"{label} - Tidy3D Phase (cropped)")
        fig.colorbar(im0, ax=axes[row, 0])

        im1 = axes[row, 1].imshow(phase_ref.T, extent=extent, cmap="twilight_shifted", origin="lower", vmin=-np.pi, vmax=np.pi)
        axes[row, 1].set_title(f"{label} - LPA (scaled) Phase (cropped)")
        fig.colorbar(im1, ax=axes[row, 1])

        im2 = axes[row, 2].imshow(phase_diff.T, extent=extent, cmap="RdBu_r", origin="lower", vmin=-np.pi, vmax=np.pi)
        axes[row, 2].set_title(f"{label} - Phase Difference (cropped)")
        fig.colorbar(im2, ax=axes[row, 2])

        print(f"Sample {idx} [{label}] (cropped): mean phase diff = {phase_diff.mean():.4f} rad, "
              f"std = {phase_diff.std():.4f} rad")

    fig.suptitle(f"Sample {idx}: Tidy3D vs LPA phase comparison (post-crop)")
    plt.tight_layout()
    plt.show()


# 6. Create a 2D complex field matrix (each row is represented by a different diameter).
up_flat = residual_fields_up.reshape(n_diam, -1)
down_flat = residual_fields_down.reshape(n_diam, -1)
field_matrix = np.hstack([up_flat, down_flat])  # shape: (n_diam, n_features), complex

print(f"Field matrix shape: {field_matrix.shape} (n_diam, n_features)")


# 7. Train/validation split
# Fit PCA/SVD only on the training fraction; hold out the rest to check
# whether the learned basis generalises to unseen pillar diameters.
TRAIN_FRACTION = 0.8
rng = np.random.default_rng(0)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * TRAIN_FRACTION))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])

print(f"Split: {len(train_idx)} training samples, {len(val_idx)} validation samples (of {n_diam} total)")

field_matrix_train = field_matrix[train_idx]
field_matrix_val = field_matrix[val_idx]


# 8. PCA convergence + sampling-adequacy diagnostic (fit on training data only)
variance_threshold = 0.995
train_mean = field_matrix_train.mean(axis=0, keepdims=True)
centered = field_matrix_train - train_mean
U, S, Vh = np.linalg.svd(centered, full_matrices=False)
S = S / np.sqrt(len(train_idx) - 1)  # S_i matches the std dev of component i
explained_variance_ratio = S ** 2 / np.sum(S ** 2)
cumulative_variance = np.cumsum(explained_variance_ratio)
relevant_comps = np.argmax(cumulative_variance >= variance_threshold) + 1
rank_centered = np.linalg.matrix_rank(centered)

print(f"True Physical Dimensions Found: {relevant_comps} PCA components explain {variance_threshold*100:.0f}% of data")
print(f"Proportion of Variance Explained by First {relevant_comps} Components: {cumulative_variance[relevant_comps-1]:.4f}")
print(f"Rank of Centered Field Matrix: {rank_centered}")
print(f"Ratio of Relevant Components to Rank of Matrix: {relevant_comps / rank_centered:.4f}")


# 9. Singular value spectrum (log scale) — diagnostic for rank/noise-floor elbow
plt.figure(figsize=(6, 4))
plt.semilogy(S, marker='o')
plt.xlabel("Singular value index")
plt.ylabel("Singular value (log scale)")
plt.title("Singular value spectrum")
plt.grid(True, which='both', alpha=0.3)
plt.show()


# 10. Sanity Check: Visualize the first few PCA components as 2D spatial maps
n_components_to_visualize = 3

for i in range(n_components_to_visualize):
    component_vector = Vh[i, :]
    # Split the component vector back into up and down fields.
    up_size = residual_fields_up.shape[1] * residual_fields_up.shape[2]

    component_up = component_vector[:up_size].reshape(residual_fields_up.shape[1], residual_fields_up.shape[2])
    component_down = component_vector[up_size:].reshape(residual_fields_down.shape[1], residual_fields_down.shape[2])

    # Plot amplitude and phase for both the up and down component fields --
    # the residual is an additive field now, not a ratio near 1, so the
    # magnitude carries real information (e.g. whether a mode looks like a
    # recognizable tip/tilt/defocus wavefront shape) that phase alone would hide.
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    im_amp_up = axes[0, 0].imshow(np.abs(component_up), extent=extent_up, cmap="viridis", origin="lower")
    axes[0, 0].set_title(f"PCA Component {i+1} - Up Field Amplitude")
    fig.colorbar(im_amp_up, ax=axes[0, 0])

    im_phase_up = axes[0, 1].imshow(np.angle(component_up), extent=extent_up, cmap="twilight_shifted", origin="lower", vmin=-np.pi, vmax=np.pi)
    axes[0, 1].set_title(f"PCA Component {i+1} - Up Field Phase")
    fig.colorbar(im_phase_up, ax=axes[0, 1], label='Phase (radians)')

    im_amp_down = axes[1, 0].imshow(np.abs(component_down), extent=extent_down, cmap="viridis", origin="lower")
    axes[1, 0].set_title(f"PCA Component {i+1} - Down Field Amplitude")
    fig.colorbar(im_amp_down, ax=axes[1, 0])

    im_phase_down = axes[1, 1].imshow(np.angle(component_down), extent=extent_down, cmap="twilight_shifted", origin="lower", vmin=-np.pi, vmax=np.pi)
    axes[1, 1].set_title(f"PCA Component {i+1} - Down Field Phase")
    fig.colorbar(im_phase_down, ax=axes[1, 1], label='Phase (radians)')

    plt.tight_layout()
    plt.show()



# 11. Validate the training-fit PCA basis against the held-out samples.
# Project each validation sample onto the top `relevant_comps` components
# (learned from training data only) and measure reconstruction error.
if len(val_idx) > 0:
    components = Vh[:relevant_comps]  # (relevant_comps, n_features)
    centered_val = field_matrix_val - train_mean
    projected = centered_val @ components.conj().T          # (n_val, relevant_comps)
    reconstructed_val = projected @ components + train_mean  # back to (n_val, n_features)

    recon_error = np.linalg.norm(reconstructed_val - field_matrix_val, axis=1)
    ref_norm = np.linalg.norm(field_matrix_val - train_mean, axis=1)
    relative_recon_error = recon_error / ref_norm
    print(f"  Mean relative reconstruction error: {relative_recon_error.mean():.4f}")