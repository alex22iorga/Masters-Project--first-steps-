import os
import zipfile
import glob
import numpy as np
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator


# Set to an integer (e.g. 512) to use only the first N samples from the
# dataset; set to None to use everything found in CACHE_DIR.
N_SAMPLES = 1024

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
hdf5_files = sorted(f for f in all_files if not f.endswith("batch.hdf5"))
if N_SAMPLES is not None:
    hdf5_files = hdf5_files[:N_SAMPLES]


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

    # De-embed spatial phase and formalism calibration as a complex rotation.
    up_correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    field_deembedded_up = ex_complex_up * up_correction

    tidy_data.append((pillar_diams_nm, field_deembedded_up))

# TIDY3D NORMALISATION (complex-valued, wrap-free)
# Sort by mean diameter purely for a reproducible ordering across runs
tidy_data.sort(key=lambda x: x[0].mean())
tidy_diams_nm = np.stack([x[0] for x in tidy_data])     # shape: (n_diam, 9), same sorted order as below
tidy_fields_up = np.stack([x[1] for x in tidy_data])    # shape: (n_diam, nx, ny), complex

# Grab the spatial coordinates from the last processed file
x_coords_up = sim_data["field_up"].Ex.coords['x'].values
y_coords_up = sim_data["field_up"].Ex.coords['y'].values


# 2. Load and Process LPA Data
LPA_FILENAME = "LPA_3x3_predicted_fields.npz"
lpa_data = np.load(LPA_FILENAME)
lpa_diams_nm = lpa_data["diameters_nm"]          # (n_lpa, 9)
lpa_field_up = lpa_data["field_up"]              # (n_lpa, nx_lpa, ny_lpa), complex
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


def match_sample(pool_diams_nm, diam_nm, tol_nm=1.0, pool_label="reference"):
    """Finds the sample in pool_diams_nm (n_pool, 9) whose diameters best
    match diam_nm (9,)."""
    dists = np.linalg.norm(pool_diams_nm - diam_nm[None, :], axis=1)
    best = int(np.argmin(dists))
    if dists[best] > tol_nm:
        print(f"WARNING: nearest {pool_label} sample is {dists[best]:.3f}nm away in "
              f"diameter-space (no exact match found)")
    return best


def match_lpa_sample(diam_nm, tol_nm=1.0):
    """Finds the LPA sample whose 9 diameters best match this Tidy3D sample."""
    return match_sample(lpa_diams_nm, diam_nm, tol_nm, pool_label="LPA")


# Regrid LPA field into the shape of the Tidy3D Matrix
n_diam = tidy_fields_up.shape[0]
reference_fields_up = np.empty_like(tidy_fields_up)

for i in range(n_diam):
    lpa_idx = match_lpa_sample(tidy_diams_nm[i])
    reference_fields_up[i] = regrid_complex_to(
        lpa_field_up[lpa_idx], lpa_x_um, lpa_y_um, x_coords_up, y_coords_up
    )

# lpa_field_up is the full native-resolution LPA array for all samples
# (~18 GB at 8192 samples) -- only needed above to build the much smaller
# reference_fields_up. Freeing it here keeps that off the table for the
# PCA/SVD below, same fix as Checks_Before_v3.py / XGB.py.
del lpa_field_up, lpa_data


# Scale/Normalise the Amplitudes of the 2 Models (alpha*amplitude(LPA) is similar to amplitude(Tidy3D))
def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)  # min |alpha*ref - tgt|


def fit_joint_scale(refs, target):
    """Jointly solves for complex scale coefficients c_i minimizing
    |sum_i c_i * refs[i] - target|^2 (complex linear least squares).
    Generalizes fit_global_scale to more than one reference field, so the
    combined fit accounts for correlation between the reference fields
    instead of fitting each one sequentially against what's left over."""
    target_flat = target.reshape(-1)
    A = np.stack([r.reshape(-1) for r in refs], axis=1)
    coeffs, *_ = np.linalg.lstsq(A, target_flat, rcond=None)
    return coeffs


alpha_up = fit_global_scale(reference_fields_up, tidy_fields_up)
print(f"Global reference scale fit: up alpha={alpha_up:.4g} (|.|={abs(alpha_up):.4g}, "
      f"angle={np.angle(alpha_up):.4f} rad)")

reference_fields_up = reference_fields_up * alpha_up


# 3. Crop to the LPA-covered region before building the PCA input.
# The Tidy3D field-monitor window is marginally larger than the LPA window.
def crop_to_bounds(x, y, field):
    x_mask = (x >= lpa_x_um.min()) & (x <= lpa_x_um.max())
    y_mask = (y >= lpa_y_um.min()) & (y <= lpa_y_um.max())
    return x[x_mask], y[y_mask], field[:, x_mask][:, :, y_mask]

_, _, tidy_fields_up = crop_to_bounds(x_coords_up, y_coords_up, tidy_fields_up)
x_coords_up, y_coords_up, reference_fields_up = crop_to_bounds(x_coords_up, y_coords_up, reference_fields_up)
residual_fields_up = tidy_fields_up - reference_fields_up  # Redundancy (residual) matrix: Tidy3D - LPA
print(f"Cropped fields to LPA bounds: up {tidy_fields_up.shape[1:]}")


# 4. Train/validation split
# Fit PCA/SVD only on the training fraction; hold out the rest to check
# whether the learned basis generalises to unseen pillar diameters.
TRAIN_FRACTION = 0.8
rng = np.random.default_rng(0)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * TRAIN_FRACTION))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])

print(f"Split: {len(train_idx)} training samples, {len(val_idx)} validation samples (of {n_diam} total)")

variance_threshold = 0.995


# 5. PCA helpers
def pca_fit(matrix_train, threshold=variance_threshold):
    mean = matrix_train.mean(axis=0, keepdims=True)
    centered = matrix_train - mean
    U, S, Vh = np.linalg.svd(centered, full_matrices=False)
    evr = S ** 2 / np.sum(S ** 2)
    ncomp = int(np.argmax(np.cumsum(evr) >= threshold) + 1)
    return mean, Vh[:ncomp], ncomp, evr


def pca_project(matrix, mean, comps):
    return (matrix - mean) @ comps.conj().T


def pca_reconstruct(C, mean, comps):
    return C @ comps + mean


def field_level_error(recon, truth, mean):
    num = np.linalg.norm(recon - truth, axis=1)
    den = np.linalg.norm(truth - mean, axis=1)
    return num / den


def run_residual_pca(label, residual_field, train_idx, val_idx, threshold=variance_threshold):
    """Flattens residual_field (n_diam, nx, ny) to (n_diam, n_features), fits
    PCA on the training split, and reports the same convergence + held-out
    reconstruction diagnostics for every residual field this file checks
    (LPA alone, then the LPA+CDA, joint-fit and CDA-only variants below).
    Returns the mean relative held-out
    reconstruction error (or None if there's no validation split)."""
    field_matrix = residual_field.reshape(residual_field.shape[0], -1)
    print(f"\n=== {label}: field matrix shape {field_matrix.shape} (n_diam, n_features) ===")

    field_matrix_train = field_matrix[train_idx]
    field_matrix_val = field_matrix[val_idx]

    mean, comps, ncomp, evr = pca_fit(field_matrix_train, threshold)
    cumulative_variance = np.cumsum(evr)
    rank_centered = np.linalg.matrix_rank(field_matrix_train - mean)

    print(f"[{label}] True Physical Dimensions Found: {ncomp} PCA components explain {threshold*100:.0f}% of data")
    print(f"[{label}] Proportion of Variance Explained by First {ncomp} Components: {cumulative_variance[ncomp-1]:.4f}")
    print(f"[{label}] Rank of Centered Field Matrix: {rank_centered}")
    print(f"[{label}] Ratio of Relevant Components to Rank of Matrix: {ncomp / rank_centered:.4f}")

    mean_relative_error = None
    if len(val_idx) > 0:
        C_val = pca_project(field_matrix_val, mean, comps)
        reconstructed_val = pca_reconstruct(C_val, mean, comps)
        relative_recon_error = field_level_error(reconstructed_val, field_matrix_val, mean)
        mean_relative_error = float(relative_recon_error.mean())
        print(f"[{label}] Mean relative reconstruction error: {mean_relative_error:.4f}")
    return mean_relative_error


# 6. Run the LPA-only residual PCA (Tidy3D - alpha*LPA, already computed above).
lpa_mean_error = run_residual_pca("LPA", residual_fields_up, train_idx, val_idx)


# 7. Load CDA-predicted fields (CDA_field.py's output) and build a combined LPA+CDA reference.

# CDA_FILENAME = "CDA_3x3_predicted_fields_no_self_image.npz"
CDA_FILENAME = "CDA_3x3_predicted_fields.npz"

if os.path.exists(CDA_FILENAME):
    cda_data = np.load(CDA_FILENAME)
    cda_diams_nm = cda_data["diameters_nm"]   # (n_cda, 9)
    cda_field_up = cda_data["field_up"]       # (n_cda, nx_cda, ny_cda), complex
    cda_x_um = cda_data["x_nm"] / 1000.0
    cda_y_um = cda_data["y_nm"] / 1000.0

    cda_reference_fields_up = np.empty_like(tidy_fields_up)
    for i in range(n_diam):
        cda_idx = match_sample(cda_diams_nm, tidy_diams_nm[i], pool_label="CDA")
        cda_reference_fields_up[i] = regrid_complex_to(
            cda_field_up[cda_idx], cda_x_um, cda_y_um, x_coords_up, y_coords_up
        )
    del cda_field_up, cda_data  # same reason as freeing lpa_field_up above


    # Fit CDA's complex scale against the residual LPA leaves behind (NOT
    # against tidy_fields_up directly -- see the comment above).
    beta_up = fit_global_scale(cda_reference_fields_up, residual_fields_up)
    print(f"\nCDA correction scale fit: up beta={beta_up:.4g} "
          f"(|.|={abs(beta_up):.4g}, angle={np.angle(beta_up):.4f} rad)")

    combined_reference_up = reference_fields_up + beta_up * cda_reference_fields_up
    residual_fields_up_combined = tidy_fields_up - combined_reference_up
    lpa_cda_mean_error = run_residual_pca("LPA+CDA", residual_fields_up_combined, train_idx, val_idx)
    
    
    # Also try a JOINT fit of LPA's and CDA's complex scales directly against
    # tidy_fields_up, instead of fitting alpha (LPA) and then beta (CDA) on
    # whatever alpha leaves behind sequentially.
    c_lpa, c_cda = fit_joint_scale([reference_fields_up, cda_reference_fields_up], tidy_fields_up)
    print(f"\nJoint LPA+CDA scale fit: c_lpa={c_lpa:.4g} (|.|={abs(c_lpa):.4g}), "
          f"c_cda={c_cda:.4g} (|.|={abs(c_cda):.4g})")

    combined_reference_up_joint = c_lpa * reference_fields_up + c_cda * cda_reference_fields_up
    residual_fields_up_combined_joint = tidy_fields_up - combined_reference_up_joint
    lpa_cda_joint_mean_error = run_residual_pca("LPA+CDA (joint fit)", residual_fields_up_combined_joint, train_idx, val_idx)


    # Also fit CDA alone against the full Tidy3D field (no LPA) to see how well it does on its own.
    beta_up_only = fit_global_scale(cda_reference_fields_up, tidy_fields_up)
    print(f"\nCDA-only scale fit: up beta={beta_up_only:.4g} "
          f"(|.|={abs(beta_up_only):.4g}, angle={np.angle(beta_up_only):.4f} rad)")
    residual_fields_up_cda_only = tidy_fields_up - beta_up_only * cda_reference_fields_up
    cda_only_mean_error = run_residual_pca("CDA-only", residual_fields_up_cda_only, train_idx, val_idx)


    print("\n=== Summary: mean relative reconstruction error (lower = better) ===")
    print(f"  LPA only:          {lpa_mean_error:.4f}" if lpa_mean_error is not None else "  LPA only:          n/a")
    print(f"  LPA+CDA:           {lpa_cda_mean_error:.4f}" if lpa_cda_mean_error is not None else "  LPA+CDA:           n/a")
    print(f"  LPA+CDA (joint):   {lpa_cda_joint_mean_error:.4f}" if lpa_cda_joint_mean_error is not None else "  LPA+CDA (joint):   n/a")
    print(f"  CDA only:          {cda_only_mean_error:.4f}" if cda_only_mean_error is not None else "  CDA only:          n/a")
else:
    print(f"\n{CDA_FILENAME} not found -- run CDA_field.py first to generate it. "
          f"Skipping the LPA+CDA comparison.")