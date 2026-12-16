import os
import zipfile
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator
import jax.numpy as jnp
from scipy.optimize import minimize
import jax
jax.config.update("jax_enable_x64", True)   # must be set before any JAX tracing/JIT below
from LPA import (
    build_isolated_pillar_solver,
    build_and_propagate_sample,
)


# 1. Load and Process Tidy3D Data
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"
OUT_DIR = "Gradient_Compare_outputs"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)

os.makedirs(OUT_DIR, exist_ok=True)

summary_lines = []


def log(line=""):
    print(line, flush=True)
    summary_lines.append(str(line))


def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    log(f"  [saved] {path}")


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
savefig(fig, "fig1_tidy_phase_up.png")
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
savefig(fig, "fig2_tidy_phase_down.png")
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
# Hold out a fraction of samples so the gradient-inversion smoke test below
# runs on a diameter set unseen elsewhere in this script.
TRAIN_FRACTION = 0.8
rng = np.random.default_rng(0)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * TRAIN_FRACTION))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])

log(f"Split: {len(train_idx)} training samples, {len(val_idx)} validation samples (of {n_diam} total)")

field_matrix_train = field_matrix[train_idx]
field_matrix_val = field_matrix[val_idx]

# Compute the mean of the training field matrix for later normalisation in the relative error calculation
train_mean = field_matrix_train.mean(axis=0, keepdims=True)


# 8. Gradient-Based Optimisation
# Instead of regressing "9 diameters -> field" from a handful of samples (the
# approach that failed at ~87-97% relative error for every regressor tried),
# we directly optimise the 9 pillar diameters against the REAL (approximate
# but differentiable) LPA physics model using EXACT gradients from JAX
# autodiff. There is no PCA, no regression, no fitted surrogate anywhere in
# this code path -- only the physics model (solver + stairstep + angular-
# spectrum propagation) and a least-squares field-matching objective.
#
# IMPORTANT: the Tidy3D target field lives on the CROPPED TIDY3D grid, while
# the LPA forward model always produces fields on its own FIXED native grid
# (independent of diameters). scipy's RegularGridInterpolator used by
# regrid_complex_to() is not JAX-differentiable, so it must never be called
# from inside a function passed to jax.grad. Instead we regrid the TARGET
# field onto the LPA native grid ONCE, as ordinary numpy/scipy preprocessing
# outside of any traced function, and then compare the (fully-JAX) forward
# model's native-grid output directly against that fixed-grid target.

log("\nBuilding isolated-pillar LPA solver (JIT warmup can take ~15-20s)...")
solver = build_isolated_pillar_solver()


def predict_fields_native(d_nm):
    """Pure-JAX forward model: 9 pillar diameters (nm) -> (up_field, down_field)
    on the LPA's fixed native grid. Fully differentiable w.r.t. d_nm."""
    t, r, T, R = solver(d_nm)
    up_field, down_field, _, _, _, _, _ = build_and_propagate_sample(d_nm, t, r)
    return up_field, down_field

 
# The LPA native grid's 1D coordinate axes do not depend on the diameters, so
# we only need to compute them once (using any diameter vector) and reuse
# them for every validation sample's target-regridding below.
_probe_d_nm = jnp.full((9,), 120.0, dtype=jnp.float64)
_probe_t, _probe_r, _, _ = solver(_probe_d_nm)
_, _, _, _X_native_nm, _Y_native_nm, _, _ = build_and_propagate_sample(_probe_d_nm, _probe_t, _probe_r)
x_native_um = np.asarray(_X_native_nm[:, 0]) / 1000.0  # nm -> um
y_native_um = np.asarray(_Y_native_nm[0, :]) / 1000.0


def make_target_on_native_grid(tidy_field_up_cropped, tidy_field_down_cropped):
    """One-time numpy/scipy regridding of a Tidy3D target field (on the
    cropped Tidy3D grid) onto the LPA's fixed native grid. This is ordinary
    (non-JAX) preprocessing done ONCE per validation sample -- never call
    this from inside loss()/grad_fn()."""
    target_up_native = regrid_complex_to(
        tidy_field_up_cropped, x_coords_up, y_coords_up, x_native_um, y_native_um
    )
    target_down_native = regrid_complex_to(
        tidy_field_down_cropped, x_coords_down, y_coords_down, x_native_um, y_native_um
    )
    return jnp.asarray(target_up_native), jnp.asarray(target_down_native)


def loss(d_nm, target_up_native, target_down_native):
    """Real scalar least-squares field-matching loss, using the SAME
    alpha_up/alpha_down global scale factors fit earlier in this file (not
    refit here)."""
    predicted_up, predicted_down = predict_fields_native(d_nm)
    diff_up = alpha_up * predicted_up - target_up_native
    diff_down = alpha_down * predicted_down - target_down_native
    return jnp.sum(jnp.abs(diff_up) ** 2) + jnp.sum(jnp.abs(diff_down) ** 2)


# Exact gradient of the loss w.r.t. the diameters only (argnums=0); the
# target fields are fixed data, not something to differentiate w.r.t.
grad_fn = jax.grad(loss, argnums=0)


def _scipy_loss_and_grad(d_np, target_up_native, target_down_native):
    """scipy.optimize.minimize-compatible (value, grad) wrapper: numpy in,
    numpy out, with the actual compute done by the JAX loss/grad_fn above."""
    d_jax = jnp.asarray(d_np, dtype=jnp.float64)
    loss_value = loss(d_jax, target_up_native, target_down_native)
    grad_value = grad_fn(d_jax, target_up_native, target_down_native)
    return float(loss_value), np.asarray(grad_value, dtype=np.float64)


def invert_target_gradient(target_up_native, target_down_native, n_restarts=5, seed=0):
    """Multi-restart L-BFGS-B inversion of the 9 pillar diameters against a
    fixed target field, using EXACT JAX gradients (not finite differences).
    Mirrors the multi-restart / same-bounds structure used elsewhere in this
    project's surrogate-based inversion, but the gradient here is exact."""
    bounds = [(70.0, 170.0)] * 9  # nm, matches the diameter sweep bounds used elsewhere
    rng = np.random.default_rng(seed)
    best_result = None
    for i in range(n_restarts):
        d0 = rng.uniform(70.0, 170.0, size=9)
        result = minimize(
            _scipy_loss_and_grad,
            d0,
            args=(target_up_native, target_down_native),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 200},
        )
        log(f"  restart {i}: final loss = {result.fun:.6g} (nit={result.nit})")
        if best_result is None or result.fun < best_result.fun:
            best_result = result
    return best_result


# Smoke test: invert ONE held-out validation sample's Tidy3D target field
# back to pillar diameters using ONLY the differentiable physics model.
log("\n=== Gradient-Based Inversion Smoke Test (validation sample) ===")
smoke_idx = val_idx[0]
target_up_native, target_down_native = make_target_on_native_grid(
    tidy_fields_up[smoke_idx], tidy_fields_down[smoke_idx]
)


# Gradient sanity check: confirm the physics model actually produces
# usable gradients before trusting any optimizer result. If some op in the
# chain silently blocks gradient flow, grad_fn returns exact zeros (or NaN),
# and L-BFGS-B would then appear to "converge" for the wrong reason.
log("\n--- Gradient sanity check (at true diameters) ---")
_true_d_check = np.asarray(tidy_diams_nm[smoke_idx])
sanity_grad = grad_fn(
    jnp.asarray(_true_d_check, dtype=jnp.float64),
    target_up_native, target_down_native
)
sanity_grad_np = np.asarray(sanity_grad)
log(f"Gradient (d loss / d diameter_i, nm): {sanity_grad_np}")
log(f"  contains NaN: {np.any(np.isnan(sanity_grad_np))}")
log(f"  contains Inf: {np.any(np.isinf(sanity_grad_np))}")
log(f"  all exactly zero: {np.allclose(sanity_grad_np, 0.0, atol=1e-10)}")
log(f"  gradient norm: {np.linalg.norm(sanity_grad_np):.6g}")
if np.any(np.isnan(sanity_grad_np)) or np.any(np.isinf(sanity_grad_np)):
    raise RuntimeError("Gradient sanity check FAILED: NaN/Inf in gradient.")
if np.allclose(sanity_grad_np, 0.0, atol=1e-10):
    raise RuntimeError(
        "Gradient sanity check FAILED: gradient is exactly zero. The "
        "optimizer cannot make progress from any starting point -- do not "
        "trust any result below until this is fixed."
    )
log("Gradient sanity check PASSED: gradient is finite and non-zero.\n")


t_smoke_start = time.time()
smoke_result = invert_target_gradient(target_up_native, target_down_native, n_restarts=3, seed=0)
t_smoke_end = time.time()


recovered_diams_nm = np.asarray(smoke_result.x)
true_diams_nm = np.asarray(tidy_diams_nm[smoke_idx])
pct_error = np.abs(recovered_diams_nm - true_diams_nm) / true_diams_nm * 100.0
mean_pct_error = pct_error.mean()

true_loss_value, _ = _scipy_loss_and_grad(true_diams_nm, target_up_native, target_down_native)

log(f"Validation sample index: {smoke_idx}")
log(f"Recovered diameters (nm): {np.round(recovered_diams_nm, 2)}")
log(f"True diameters      (nm): {np.round(true_diams_nm, 2)}")
log(f"Per-pillar % error: {np.round(pct_error, 2)}")
log(f"Mean %% error across 9 pillars: {mean_pct_error:.2f}%%".replace("%%", "%"))
log(f"Final loss at recovered diameters: {smoke_result.fun:.6g}")
log(f"Loss at TRUE diameters (LPA-achievable baseline, not necessarily zero "
      f"since LPA only approximates coupled-pillar physics): {true_loss_value:.6g}")
log(f"Total inversion wall time ({3} restarts, incl. one-time JIT compile): "
      f"{t_smoke_end - t_smoke_start:.1f}s")


# Field-space relative error at the recovered diameters, using the SAME
# normalization convention as Compare_MLP.py's Linear/RBF/MLP table and its
# inverse-design degeneracy check: numerator and denominator both live in
# residual-space, normalized by ||true residual - train_mean|| (NOT by
# ||target|| directly -- that would be a different, non-comparable scale).
predicted_up_at_recovered, predicted_down_at_recovered = predict_fields_native(
    jnp.asarray(recovered_diams_nm, dtype=jnp.float64)
)

# Regrid the recovered-design prediction from the LPA native grid back onto
# the Tidy3D cropped grid, so it lives in the same space as field_matrix_val.
pred_up_tidygrid = regrid_complex_to(
    np.asarray(predicted_up_at_recovered), x_native_um, y_native_um, x_coords_up, y_coords_up
)
pred_down_tidygrid = regrid_complex_to(
    np.asarray(predicted_down_at_recovered), x_native_um, y_native_um, x_coords_down, y_coords_down
)

# smoke_idx = val_idx[0], so its row in field_matrix_val/ref_norm is position 0
val_pos = 0

numerator_up = alpha_up * pred_up_tidygrid - tidy_fields_up[smoke_idx]
numerator_down = alpha_down * pred_down_tidygrid - tidy_fields_down[smoke_idx]
numerator_flat = np.concatenate([numerator_up.ravel(), numerator_down.ravel()])
numerator_norm = np.linalg.norm(numerator_flat)

ref_norm_this_sample = np.linalg.norm(field_matrix_val[val_pos] - train_mean)
field_relative_error_same_scale = numerator_norm / ref_norm_this_sample

log(f"\nField-space relative error (same normalization as Linear/RBF/MLP table): "
      f"{100*field_relative_error_same_scale:.2f}%")
log(f"  (directly comparable to: Linear=89.39%, RBF=86.65%, MLP=98.34%)")
log(f"  (compare to mean % diameter error: {mean_pct_error:.2f}%)")


# Timing: single loss+grad evaluation, AFTER JIT warmup (needed to size
# restart budgets for later, larger-scale work).
_ = _scipy_loss_and_grad(true_diams_nm, target_up_native, target_down_native)  # ensure warm

n_timing_reps = 10
t0 = time.perf_counter()
for _ in range(n_timing_reps):
    _scipy_loss_and_grad(true_diams_nm, target_up_native, target_down_native)
t1 = time.perf_counter()
per_eval_ms = (t1 - t0) / n_timing_reps * 1000.0
log(f"Single loss+grad evaluation time (post-warmup, mean of {n_timing_reps}): "
      f"{per_eval_ms:.2f} ms")


# Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ - summary.txt has the full log.")