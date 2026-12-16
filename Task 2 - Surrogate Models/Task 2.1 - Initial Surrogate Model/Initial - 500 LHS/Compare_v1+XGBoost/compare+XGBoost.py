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
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

# 1. Load and Process Tidy3D Data
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)

OUT_DIR = "compare_xgboost_outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [saved] {path}")


summary_lines = []


def log(line=""):
    print(line, flush=True)
    summary_lines.append(str(line))


# Ensure Tidy3D data is extracted
if os.path.exists(ZIP_FILENAME) and not os.path.exists(CACHE_DIR):
    log(f"Extracting {ZIP_FILENAME} to {CACHE_DIR}...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_FILENAME, 'r') as zip_ref:
        zip_ref.extractall(CACHE_DIR)

log("Processing Tidy3D data...")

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
indices_to_plot = [0, 3, 5]  # arbitrary sample indices (post mean-diameter sort)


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
savefig(fig, "fig1_phase_tidy_up.png")
plt.show()


x_coords_down = sim_data["field_down"].Ex.coords['x'].values
y_coords_down = sim_data["field_down"].Ex.coords['y'].values
extent_down = [x_coords_down[0], x_coords_down[-1], y_coords_down[0], y_coords_down[-1]]

# Plot three different diameters side-by-side
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
indices_to_plot = [0, 3, 5]  # arbitrary sample indices (post mean-diameter sort)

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
savefig(fig, "fig2_phase_tidy_down.png")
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
        log(f"WARNING: nearest LPA sample is {dists[best]:.3f}nm away in diameter-space "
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
log(f"Global reference scale fit: up alpha={alpha_up:.4g} (|.|={abs(alpha_up):.4g}, "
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

        log(f"Sample {idx} [{label}]: mean phase diff = {phase_diff.mean():.4f} rad, "
              f"std = {phase_diff.std():.4f} rad")

    fig.suptitle(f"Sample {idx}: Tidy3D vs LPA phase comparison")
    plt.tight_layout()
    savefig(fig, f"fig3_phase_compare_sample{idx}.png")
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
log(f"Cropped fields to LPA bounds: up {tidy_fields_up.shape[1:]}, down {tidy_fields_down.shape[1:]}")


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

        log(f"Sample {idx} [{label}] (cropped): mean phase diff = {phase_diff.mean():.4f} rad, "
              f"std = {phase_diff.std():.4f} rad")

    fig.suptitle(f"Sample {idx}: Tidy3D vs LPA phase comparison (post-crop)")
    plt.tight_layout()
    savefig(fig, f"fig4_phase_compare_cropped_sample{idx}.png")
    plt.show()


# 6. Create a 2D complex field matrix (each row is represented by a different diameter).
up_flat = residual_fields_up.reshape(n_diam, -1)
down_flat = residual_fields_down.reshape(n_diam, -1)
field_matrix = np.hstack([up_flat, down_flat])  # shape: (n_diam, n_features), complex

log(f"Field matrix shape: {field_matrix.shape} (n_diam, n_features)")


# 7. Train/validation split
# Fit PCA/SVD only on the training fraction; hold out the rest to check
# whether the learned basis generalises to unseen pillar diameters.
TRAIN_FRACTION = 0.8
rng = np.random.default_rng(0)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * TRAIN_FRACTION))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])

log(f"Split: {len(train_idx)} training samples, {len(val_idx)} validation samples (of {n_diam} total)")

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

log(f"True Physical Dimensions Found: {relevant_comps} PCA components explain {variance_threshold*100:.0f}% of data")
log(f"Proportion of Variance Explained by First {relevant_comps} Components: {cumulative_variance[relevant_comps-1]:.4f}")
log(f"Rank of Centered Field Matrix: {rank_centered}")
log(f"Ratio of Relevant Components to Rank of Matrix: {relevant_comps / rank_centered:.4f}")


# 9. Singular value spectrum (log scale) — diagnostic for rank/noise-floor elbow
fig = plt.figure(figsize=(6, 4))
plt.semilogy(S, marker='o')
plt.xlabel("Singular value index")
plt.ylabel("Singular value (log scale)")
plt.title("Singular value spectrum")
plt.grid(True, which='both', alpha=0.3)
savefig(fig, "fig5_singular_values.png")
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
    savefig(fig, f"fig6_pca_component_{i+1}.png")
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
    log(f"  Mean relative reconstruction error: {relative_recon_error.mean():.4f}")


# 12. Coefficient targets for the surrogates (same projection as step 11)
C_train = centered @ components.conj().T      # (n_train, relevant_comps), complex
C_val   = projected                            # already computed in step 11

d_train_nm = tidy_diams_nm[train_idx]          # (n_train, 9), real
d_val_nm   = tidy_diams_nm[val_idx]

# Standardize diameters — matters for the RBF lengthscale/MLP weight init,
# harmless for linear
d_mean = d_train_nm.mean(axis=0, keepdims=True)
d_std  = d_train_nm.std(axis=0, keepdims=True)
d_train = (d_train_nm - d_mean) / d_std
d_val   = (d_val_nm - d_mean) / d_std


# 13. Linear surrogate: ordinary least squares, d -> coefficients
A_train = np.hstack([d_train, np.ones((d_train.shape[0], 1))])   # bias column
W_lin, *_ = np.linalg.lstsq(A_train, C_train, rcond=None)         # complex weights, real input

def predict_linear(d_std_input):
    A = np.hstack([d_std_input, np.ones((d_std_input.shape[0], 1))])
    return A @ W_lin

C_val_pred_lin = predict_linear(d_val)


# 14. Nonlinear surrogate: ARD RBF network — one lengthscale per input
# dimension (per pillar diameter) instead of a single isotropic l, so the
# model can learn that some pillars' diameters matter more than others.
def evaluate_basis_functions(l, X, Z):
    """l: scalar or length-n_dims array of per-dimension lengthscales."""
    l = np.atleast_1d(l)
    Xs = X / l[None, :]
    Zs = Z / l[None, :]
    X2 = np.sum(Xs**2, 1)
    Z2 = np.sum(Zs**2, 1)
    ones_Z = np.ones(Z.shape[0])
    ones_X = np.ones(X.shape[0])
    r2 = np.outer(X2, ones_Z) - 2 * np.dot(Xs, Zs.T) + np.outer(ones_X, Z2)
    return np.exp(-0.5 * r2)

def fit_rbf(l, lam, X_centers, X_train, C_train):
    """Ridge-regularised RBF network — centers = training diameters themselves."""
    Phi = evaluate_basis_functions(l, X_train, X_centers)      # (n_train, n_centers), real
    reg = lam * np.eye(Phi.shape[1])
    return np.linalg.solve(Phi.conj().T @ Phi + reg, Phi.conj().T @ C_train)

def predict_rbf(l, X_centers, W, X_query):
    return evaluate_basis_functions(l, X_query, X_centers) @ W

# k-fold CV over lengthscale(s) l and ridge lambda, on the training set only
def kfold_cv_error(l, lam, X, C, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X.shape[0])
    folds = np.array_split(idx, k)
    errs = []
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        W = fit_rbf(l, lam, X[tr], X[tr], C[tr])
        C_pred = predict_rbf(l, X[tr], W, X[te])
        errs.append(np.linalg.norm(C_pred - C[te]) / np.linalg.norm(C[te]))
    return np.mean(errs)

# A grid search over (n_dims + 1) hyperparameters is infeasible (5^10
# evaluations), so optimize the CV loss directly. Work in log-space so
# lengthscales/lambda stay positive, and multi-start since the loss is
# non-convex in these parameters.
n_dims = d_train.shape[1]

def cv_objective(log_params):
    l_vec = np.exp(log_params[:n_dims])
    lam = np.exp(log_params[-1])
    return kfold_cv_error(l_vec, lam, d_train, C_train)


# We'll try 8 different starting guesses, and remember the best one.
rng_init = np.random.default_rng(1)
best_result_so_far = None
num_attempts = 8
for attempt_number in range(num_attempts):

    # Step 1: pick a starting guess for this attempt
    if attempt_number == 0:
        # First attempt: use a specific guess that worked well before
        starting_guess = []
        for dim in range(n_dims):
            starting_guess.append(np.log(2.0))   # one per lengthscale
        starting_guess.append(np.log(2.0))        # one more for lambda
        starting_guess = np.array(starting_guess)
    else:
        # Other attempts: random guess, centered near that same good value
        starting_guess = rng_init.normal(
            loc=np.log(2.0),
            scale=0.7,
            size=n_dims + 1
        )

    # Step 2: run the optimizer starting from that guess
    result = minimize(cv_objective, starting_guess, method="L-BFGS-B")

    # Step 3: keep this result only if it's the best one so far
    if best_result_so_far is None:
        best_result_so_far = result
    elif result.fun < best_result_so_far.fun:
        best_result_so_far = result

# Now pull the winning hyperparameters back out of log-space
l_best = np.exp(best_result_so_far.x[:n_dims])
lam_best = np.exp(best_result_so_far.x[-1])
cv_err = best_result_so_far.fun

log(f"ARD RBF CV best: l={np.round(l_best, 3)}, lambda={lam_best:.4g}, mean CV rel error={cv_err:.4f}")


W_rbf = fit_rbf(l_best, lam_best, d_train, d_train, C_train)
C_val_pred_rbf = predict_rbf(l_best, d_train, W_rbf, d_val)


# 14b. Nonlinear surrogate #2: MLP regressor, d -> coefficients.
# sklearn's MLPRegressor only predicts real-valued outputs, so the complex
# coefficients are stacked as [Re(C), Im(C)] and split back apart afterwards.
def complex_to_stacked(C):
    return np.hstack([C.real, C.imag])

def stacked_to_complex(C_stacked):
    n = C_stacked.shape[1] // 2
    return C_stacked[:, :n] + 1j * C_stacked[:, n:]

Y_train_mlp = complex_to_stacked(C_train)

mlp_base = MLPRegressor(
    hidden_layer_sizes=(32, 16),
    solver="adam",
    activation="relu",
    tol=1e-6,
    max_iter=1000000,
    random_state=0,
)

# Regularisation strength and initial learning rate via GridSearchCV.
param_grid_mlp = {
    "alpha": 10.0 ** -np.arange(2, 6),
    "learning_rate_init": [0.01, 0.1, 0.5],
}

cv_mlp = KFold(n_splits=5, shuffle=True, random_state=0)
grid_search_mlp = GridSearchCV(
    estimator=mlp_base,
    param_grid=param_grid_mlp,
    cv=cv_mlp,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
)
grid_search_mlp.fit(d_train, Y_train_mlp)
log(f"MLP CV best params: {grid_search_mlp.best_params_}")
mlp_model = grid_search_mlp.best_estimator_

def predict_mlp(d_std_input):
    return stacked_to_complex(mlp_model.predict(d_std_input))

C_val_pred_mlp = predict_mlp(d_val)



# 14c. Nonlinear surrogate #3: XGBoost regressor, d -> coefficients.
# XGBRegressor only predicts real-valued outputs, so the complex
# coefficients are stacked as [Re(C), Im(C)] and split back apart afterwards.
def complex_to_stacked(C):
    return np.hstack([C.real, C.imag])


def stacked_to_complex(C_stacked):
    n = C_stacked.shape[1] // 2
    return C_stacked[:, :n] + 1j * C_stacked[:, n:]


Y_train_xgb = complex_to_stacked(C_train)

xgb_base = MultiOutputRegressor(
    XGBRegressor(
        n_estimators=500,
        objective="reg:squarederror",
        random_state=0,
        n_jobs=-1,
    )
)

# Regularisation strength and learning rate via GridSearchCV.
param_grid_xgb = {
    "estimator__max_depth": [2, 3, 5],
    "estimator__learning_rate": [0.05, 0.1, 0.5],
    "estimator__reg_alpha": 10.0 ** -np.arange(1, 6),
}

cv_xgb = KFold(n_splits=5, shuffle=True, random_state=0)
grid_search_xgb = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid_xgb,
    cv=cv_xgb,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
)
grid_search_xgb.fit(d_train, Y_train_xgb)
log(f"XGBoost CV best params: {grid_search_xgb.best_params_}")
xgb_model = grid_search_xgb.best_estimator_


def predict_xgb(d_std_input):
    return stacked_to_complex(xgb_model.predict(d_std_input))


C_val_pred_xgb = predict_xgb(d_val)



# 15. Linear vs. RBF vs. MLP: end-to-end field prediction from diameters only
def reconstruct_from_coeffs(C_pred):
    return C_pred @ components + train_mean

err_lin = np.linalg.norm(reconstruct_from_coeffs(C_val_pred_lin) - field_matrix_val, axis=1) / ref_norm
err_rbf = np.linalg.norm(reconstruct_from_coeffs(C_val_pred_rbf) - field_matrix_val, axis=1) / ref_norm
err_mlp = np.linalg.norm(reconstruct_from_coeffs(C_val_pred_mlp) - field_matrix_val, axis=1) / ref_norm
err_xgb = np.linalg.norm(reconstruct_from_coeffs(C_val_pred_xgb) - field_matrix_val, axis=1) / ref_norm


log(f"{'Model':>10} {'Error %':>10}")
log(f"{'Linear':>10} {100*err_lin.mean():>9.2f}%")
log(f"{'RBF':>10} {100*err_rbf.mean():>9.2f}%")
log(f"{'MLP':>10} {100*err_mlp.mean():>9.2f}%")
log(f"{'XGBoost':>10} {100*err_xgb.mean():>9.2f}%")

with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")
