import os
import glob
import time
import zipfile
import numpy as np
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator, interp1d
import jax

jax.config.update("jax_enable_x64", True)  # must be set before any JAX tracing
from LPA_new import build_isolated_pillar_solver  # single-pillar solver (JAX, vmapped)

# Configuration
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"
LPA_FILENAME = "LPA_3x3_predicted_fields.npz"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)

train_fraction = 0.8
variance_threshold = 0.995
rng_seed = 0                      # same split seed as v1 for comparability

USE_AUGMENTATION = True           # auto-disabled if the consistency check fails
AUG_VERIFY_TOL = 0.05             # rel. error tolerance for augmentation check

# Sobol only uses 11 different values for the diameters.
N_T_GRID = 11
T_CACHE_FILE = "t_of_d_cache.npz"

# Set to an integer (e.g. 512) to use only the first N samples from the
# dataset; set to None to use everything found in CACHE_DIR.
N_SAMPLES = 8192

OUT_DIR = f"{N_SAMPLES}_Outputs_Compare_v6_RBF"


_T0 = time.time()


def stage(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)

# Pillar-index <-> grid-position mapping. LPA.py's build_stairstep_field uses
# k = idx_x * n_array + idx_y. Tidy3D's structure order must share this convention.
# In this file's (row=y-rank, col=x-rank) convention that is TRANSPOSED=True.
# The augmentation consistency check below verifies it at runtime regardless.
PILLAR_ORDER_TRANSPOSED = True


os.makedirs(OUT_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [saved] {path}")


summary_lines = []


def log(line=""):
    print(line, flush=True)
    summary_lines.append(str(line))


# 1. Load and process Tidy3D data (identical to v1, up monitor only)
if os.path.exists(ZIP_FILENAME) and not os.path.exists(CACHE_DIR):
    print(f"Extracting {ZIP_FILENAME} to {CACHE_DIR}...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_FILENAME, "r") as zip_ref:
        zip_ref.extractall(CACHE_DIR)

stage("Processing Tidy3D data...")

# Find all hdf5 files
all_files = glob.glob(os.path.join(CACHE_DIR, "*.hdf5"))

# Filter out the master batch metadata file
hdf5_files = sorted(f for f in all_files if not f.endswith("batch.hdf5"))

if N_SAMPLES is not None:
    hdf5_files = hdf5_files[:N_SAMPLES]
    stage(f"N_SAMPLES set: using the first {len(hdf5_files)} of {len(all_files) - 1} available samples")

tidy_data = []
for fi, file_path in enumerate(hdf5_files):
    # Safely load only the individual simulation data files
    sim_data = td.SimulationData.from_file(file_path)
    
    # Extract all 9 pillar diameters and convert to nm
    pillar_diams_nm = np.array(
        [s.geometry.radius * 2 * 1000 for s in sim_data.simulation.structures[1:10]]
    )
    
    # Extract the full 2D complex field maps (z, f are singleton dims)
    ex_complex_up = sim_data["field_up"].Ex.values[:, :, 0, 0]
    
    # De-embed spatial phase and formalism calibration as a complex rotation.
    correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    tidy_data.append((pillar_diams_nm, ex_complex_up * correction))
    if (fi + 1) % 50 == 0 or fi + 1 == len(hdf5_files):
        stage(f"  loaded {fi + 1}/{len(hdf5_files)} hdf5 files")


# TIDY3D NORMALISATION (complex-valued, wrap-free)
# Sort by mean diameter purely for a reproducible ordering across runs
tidy_data.sort(key=lambda x: x[0].mean())
tidy_diams_nm = np.stack([x[0] for x in tidy_data])     # shape: (n_diam, 9), same sorted order as below
tidy_fields_up = np.stack([x[1] for x in tidy_data])    # shape: (n_diam, nx, ny), complex

# Extract the x/y coordinates of the Tidy3D grids (identical to v1)
x_coords_up = sim_data["field_up"].Ex.coords["x"].values
y_coords_up = sim_data["field_up"].Ex.coords["y"].values


# 2. Load LPA data, regrid, alpha-scale, crop  (identical logic to v1, up monitor only)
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


def match_lpa_sample(diam_nm, tol_nm=1.0):
    """Finds the LPA sample whose 9 diameters best match this Tidy3D sample."""
    dists = np.linalg.norm(lpa_diams_nm - diam_nm[None, :], axis=1)
    best = int(np.argmin(dists))
    if dists[best] > tol_nm:
        log(f"WARNING: nearest LPA sample is {dists[best]:.3f} nm away (no exact match)")
    return best


# Regrid LPA field into the shape of the Tidy3D Matrix
n_diam = tidy_fields_up.shape[0]
reference_fields_up = np.empty_like(tidy_fields_up)
stage(f"Regridding {n_diam} LPA samples onto Tidy3D grids...")
for i in range(n_diam):
    lpa_idx = match_lpa_sample(tidy_diams_nm[i])
    reference_fields_up[i] = regrid_complex_to(lpa_field_up[lpa_idx], lpa_x_um, lpa_y_um, x_coords_up, y_coords_up)
    if (i + 1) % 50 == 0 or i + 1 == n_diam:
        stage(f"  regridded {i + 1}/{n_diam}")


# lpa_field_up is the full native-resolution LPA array for all samples
# (~18 GB at 8192 samples) -- only needed above to build the much smaller
# reference_fields_up. Freeing it here keeps that ~18 GB off the table for
# the rest of this script (PCA/SVD + ridge/RBF below), same fix as
# compare_v4_XGBoost.py and compare_v5.py. field_down is never read from the
# npz at all (down monitor dropped -- up monitor only, see section 1), so
# there's no lpa_field_down to free.
del lpa_field_up, lpa_data


# Scale/Normalise the Amplitudes of the 2 Models (alpha*amplitude(LPA) is similar to amplitude(Tidy3D))
def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)  # min |alpha*ref - tgt|


alpha_up = fit_global_scale(reference_fields_up, tidy_fields_up)
reference_fields_up *= alpha_up
log(f"alpha_up = {alpha_up:.4g}")


# Crop to the LPA-covered region before building the PCA input.
# The Tidy3D field-monitor window is marginally larger than the LPA window.
def crop_to_bounds(x, y, field):
    x_mask = (x >= lpa_x_um.min()) & (x <= lpa_x_um.max())
    y_mask = (y >= lpa_y_um.min()) & (y <= lpa_y_um.max())
    return x[x_mask], y[y_mask], field[:, x_mask][:, :, y_mask]


_, _, tidy_fields_up = crop_to_bounds(x_coords_up, y_coords_up, tidy_fields_up)
x_coords_up, y_coords_up, reference_fields_up = crop_to_bounds(x_coords_up, y_coords_up, reference_fields_up)

# Redundancy (residual) matrix: Tidy3D - LPA
residual_fields_up = tidy_fields_up - reference_fields_up
nx_up, ny_up = residual_fields_up.shape[1:]
log(f"Cropped grids: up {nx_up}x{ny_up}, samples = {n_diam}")

# Grid symmetry check (needed for clean coordinate flips in augmentation)
# coords and coords[::-1] should be symmetric about 0 (coords[i] = - coords[-1-i])
def grid_asymmetry(coords):
    return float(np.max(np.abs(coords + coords[::-1])))

for label, c in [("x_up", x_coords_up), ("y_up", y_coords_up)]:
    asym = grid_asymmetry(c)
    if asym > 1e-3:
        log(f"WARNING: grid {label} asymmetric about 0 by {asym:.4g} um; flips will incur sub-pixel error")


# 3. U-FEATURES: precompute the single-pillar complex fields

# The isolated-pillar solver is evaluated ONCE on a dense 1-D diameter grid
# spanning the sampled range; t(d) is then interpolated (Re/Im separately).
d_min, d_max = 70.0, 170.0
assert tidy_diams_nm.min() >= d_min - 1e-6 and tidy_diams_nm.max() <= d_max + 1e-6, \
    f"sampled diameters [{tidy_diams_nm.min()}, {tidy_diams_nm.max()}] exceed the design range [{d_min}, {d_max}]"
d_grid_nm = np.linspace(d_min, d_max, N_T_GRID)



stage("Building isolated-pillar solver and precomputing t(d), r(d)...")
_solver = build_isolated_pillar_solver()

SOLVER_CHUNK = 10 # Matches LPA.py's own batch size for memory safety

# This function evaluates the isolated-pillar solver over the whole d_grid_nm (N_T_GRID=11 points)
# in chunks and returns the concatenated t(d) and r(d) arrays.
def solve_t_r(d_nm_array, chunk=SOLVER_CHUNK, label="t(d),r(d)"):
    n = len(d_nm_array)
    n_chunks = (n + chunk - 1) // chunk
    ts, rs = [], []
    t_start = time.time()
    for ci, i in enumerate(range(0, n, chunk)):
        t_c, r_c, _T, _R = _solver(np.asarray(d_nm_array[i:i + chunk]))
        ts.append(np.asarray(t_c))
        rs.append(np.asarray(r_c))
        done = i + len(ts[-1])
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (n - done) / rate if rate > 0 else float("nan")
        if ci == 0:
            stage(f"  {label}: first chunk done in {elapsed:.1f}s "
                  f"(includes JIT compile); {n_chunks - 1} chunks to go")
        elif (ci + 1) % 5 == 0 or done == n:
            stage(f"  {label}: {done}/{n} diameters "
                  f"({rate:.2f}/s, ETA {eta/60:.1f} min)")
    return np.concatenate(ts), np.concatenate(rs)


# Cache: the t(d)/r(d) table depends only on (d_min, d_max, N_T_GRID) and
# LPA.py's fixed design parameters. Reruns of this script skip the solve
# entirely. Old single-quantity caches (no r_grid) are treated as stale.
t_grid = r_grid = None
if os.path.exists(T_CACHE_FILE):
    c = np.load(T_CACHE_FILE)
    have_r = "r_grid" in c.files
    if (have_r and c["n"] == N_T_GRID and np.isclose(c["d_min"], d_min) and np.isclose(c["d_max"], d_max)):
        t_grid, r_grid = c["t_grid"], c["r_grid"]
        stage(f"  loaded t(d), r(d) from cache '{T_CACHE_FILE}' ({N_T_GRID} points)")
    else:
        reason = "missing r_grid (stale pre-fix cache)" if not have_r else "parameters differ"
        stage(f"  cache '{T_CACHE_FILE}' invalid ({reason}); recomputing")

if t_grid is None:
    t_grid, r_grid = solve_t_r(d_grid_nm)
    np.savez(T_CACHE_FILE, t_grid=t_grid, r_grid=r_grid, d_min=d_min, d_max=d_max, n=N_T_GRID)
    stage(f"  t(d), r(d) computed on {N_T_GRID} points and cached to '{T_CACHE_FILE}'")

# Interpolate t(d) and r(d) separately for real and imaginary parts (cubic)
_t_re = interp1d(d_grid_nm, t_grid.real, kind="cubic")
_t_im = interp1d(d_grid_nm, t_grid.imag, kind="cubic")
_r_re = interp1d(d_grid_nm, r_grid.real, kind="cubic")
_r_im = interp1d(d_grid_nm, r_grid.imag, kind="cubic")


def t_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _t_re(d_nm) + 1j * _t_im(d_nm)


def r_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _r_re(d_nm) + 1j * _r_im(d_nm)


def u_features(diams_nm_matrix):
    """(n, 9) diameters -> (n, 36) real features
    [Re t_1..9, Im t_1..9, Re r_1..9, Im r_1..9].
    t drives the up-monitor LPA field, r drives the down-monitor LPA field"""
    t = t_of_d(diams_nm_matrix)
    r = r_of_d(diams_nm_matrix)
    return np.hstack([t.real, t.imag, r.real, r.imag])


# 4. Train/validation split (same seed & logic as v1), matrices
rng = np.random.default_rng(rng_seed)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * train_fraction))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])
log(f"Split: {len(train_idx)} train / {len(val_idx)} val")


def flatten_field(f):
    return f.reshape(f.shape[0], -1)


residual_matrix = flatten_field(residual_fields_up)
lpa_matrix = flatten_field(reference_fields_up)


# 5. Symmetry augmentation machinery
def _pos(k):
    r, c = k // 3, k % 3
    return (c, r) if PILLAR_ORDER_TRANSPOSED else (r, c)


def _idx(r, c):
    for k in range(9):
        if _pos(k) == (r, c):
            return k
    raise KeyError


def diam_perm(op):
    """Returns index array p such that new_diams = old_diams[p]."""
    p = np.empty(9, dtype=int)
    for k in range(9):
        r, c = _pos(k)
        if op == "e":
            rs, cs = r, c
        elif op == "mx":      # x -> -x  (col -> 2-col)
            rs, cs = r, 2 - c
        elif op == "my":      # y -> -y  (row -> 2-row)
            rs, cs = 2 - r, c
        elif op == "c2":
            rs, cs = 2 - r, 2 - c
        p[k] = _idx(rs, cs)
    return p


def field_op(field2d, op):
    """Apply the coordinate flip to an (nx, ny) array; x=axis0, y=axis1."""
    if op == "e":
        return field2d
    if op == "mx":
        return field2d[::-1, :]
    if op == "my":
        return field2d[:, ::-1]
    if op == "c2":
        return field2d[::-1, ::-1]
    raise KeyError(op)


AUG_OPS = ["e", "mx", "my", "c2"]


# 5b. Grouped k-fold helper - Fixes CV leakage across augmented copies
def grouped_folds(groups, k=5, seed=0):
    """Splits by unique group id, not by row. Every augmented copy of a
    sample shares its original sample's group id, so this guarantees an
    original and all of its symmetry-derived copies always land in the same
    fold together. Without this, a k-fold split over raw rows can put a
    sample's original in the training fold and its mirror/rotation in the
    test fold (or vice versa) — since the two are related by an exact,
    known transform, the model effectively gets to see a near-duplicate of
    the "held out" point, which inflates CV performance and biases
    hyperparameter selection toward settings that exploit that leak rather
    than genuine generalization."""
    unique_groups = np.unique(groups)
    rng_ = np.random.default_rng(seed)
    shuffled_groups = rng_.permutation(unique_groups)
    group_folds = np.array_split(shuffled_groups, k)
    return [np.where(np.isin(groups, gf))[0] for gf in group_folds]


# 5c. Nearest-neighbor coupling features: edge-adjacent pillar pairs on the
# 3x3 grid, via the same _pos() mapping the augmentation check above already
# validates at runtime. u_features() comes from an ISOLATED single-pillar
# solver and structurally cannot represent near-field coupling between
# neighboring pillars; these features give the regressors a direct handle on
# that coupling instead of forcing them to infer it from raw d alone.
PITCH_NM = 225.0  # must match LPA_new.py's `pitch`


def neighbor_pairs():
    """Edge-adjacent (r, c) index pairs on the 3x3 grid -- 12 pairs. Excludes
    diagonal neighbors: those are Chebyshev-adjacent but pitch_nm*sqrt(2)
    apart, so the edge-to-edge gap formula below (which assumes center-to-
    center distance == pitch_nm) would be wrong for them."""
    pairs = []
    for k1 in range(9):
        for k2 in range(k1 + 1, 9):
            r1, c1 = _pos(k1)
            r2, c2 = _pos(k2)
            if abs(r1 - r2) + abs(c1 - c2) == 1:
                pairs.append((k1, k2))
    return pairs


NEIGHBOR_PAIRS = neighbor_pairs()


def coupling_features(d, pitch_nm=PITCH_NM, pairs=NEIGHBOR_PAIRS):
    """(n, 9) diameters -> (n, 2*len(pairs)) real features: estimated
    edge-to-edge gap and a diameter cross term, per edge-adjacent pair."""
    feats = []
    for k1, k2 in pairs:
        feats.append(pitch_nm - (d[:, k1] + d[:, k2]) / 2.0)
        feats.append(d[:, k1] * d[:, k2])
    return np.stack(feats, axis=1)


# 6. u-features -> LPA-field PCA coefficients
def pca_fit(matrix_train, threshold=variance_threshold):
    mean = matrix_train.mean(axis=0, keepdims=True)
    centered = matrix_train - mean
    U, S, Vh = np.linalg.svd(centered, full_matrices=False)
    evr = S**2 / np.sum(S**2)
    ncomp = int(np.argmax(np.cumsum(evr) >= threshold) + 1)
    return mean, Vh[:ncomp], ncomp


def pca_project(matrix, mean, comps):
    return (matrix - mean) @ comps.conj().T


def pca_reconstruct(C, mean, comps):
    return C @ comps + mean


def field_level_error(recon, truth, mean):
    num = np.linalg.norm(recon - truth, axis=1)
    den = np.linalg.norm(truth - mean, axis=1)
    return num / den


# Returns the least-squares linear regression weights W such that C ~ X @ W
def linear_fit(X, C):
    A = np.hstack([X, np.ones((X.shape[0], 1))])
    W, *_ = np.linalg.lstsq(A, C, rcond=None)
    return W

# Returns the predicted PCA coefficients C_pred = X @ W
def linear_predict(W, X):
    A = np.hstack([X, np.ones((X.shape[0], 1))])
    return A @ W


log("\n=== NULL TEST: u-features -> LPA field (must be ~0%) ===")

# PCA on the LPA field matrix (train set only) to get a low-dimensional basis for the regression.
# The null test is whether the u-features can linearly predict the PCA coefficients of the LPA field.
lpa_mean, lpa_comps, lpa_ncomp = pca_fit(lpa_matrix[train_idx])
C_lpa_train = pca_project(lpa_matrix[train_idx], lpa_mean, lpa_comps)

# Precompute the u-features for train and validation sets, then standardise them.
U_train_raw = u_features(tidy_diams_nm[train_idx])
U_val_raw = u_features(tidy_diams_nm[val_idx])
u_mean = U_train_raw.mean(axis=0, keepdims=True)
u_std = U_train_raw.std(axis=0, keepdims=True)
u_std[u_std == 0] = 1.0
U_train = (U_train_raw - u_mean) / u_std
U_val = (U_val_raw - u_mean) / u_std

# Linear regression: fit the null model on the training set, then predict the
# LPA field on the validation set. This was previously missing -- U_val was
# never built and the fit/predict/check below never ran, so the "must be
# ~0%" gate the header above promises never actually executed, even though
# the RBF (u) and RBF (u+d) models below both depend on these same
# u_features(). A silent solver/ordering/scaling bug would have gone
# straight into those models with no warning.
W_null = linear_fit(U_train, C_lpa_train)
C_lpa_val = pca_project(lpa_matrix[val_idx], lpa_mean, lpa_comps)
lpa_recon_val = pca_reconstruct(linear_predict(W_null, U_val), lpa_mean, lpa_comps)
null_err = field_level_error(lpa_recon_val, lpa_matrix[val_idx], lpa_mean)
lpa_ceiling = field_level_error(pca_reconstruct(C_lpa_val, lpa_mean, lpa_comps), lpa_matrix[val_idx], lpa_mean)
log(f"LPA PCA components ({variance_threshold*100:.1f}% of variance): {lpa_ncomp}")
log(f"u-feature dim: {U_train.shape[1]} (Re/Im t x9, Re/Im r x9)")
log(f"Null-test val error (linear, u -> LPA field): {100*null_err.mean():.3f}%")
log(f"PCA truncation floor (true coeffs): {100*lpa_ceiling.mean():.3f}%")
NULL_OK = null_err.mean() < max(2.0 * lpa_ceiling.mean(), 0.02)
if NULL_OK:
    log("NULL TEST PASSED: pipeline is consistent; LPA is linear in u-features as expected.")
else:
    log(f"NULL TEST FAILED ({100*null_err.mean():.2f}% vs floor {100*lpa_ceiling.mean():.2f}%): "
        "investigate solver adapter units, diameter<->structure ordering, or alpha scaling "
        "before trusting the RBF (u)/RBF (u+d) models below.")


# 7. Augmentation consistency check (uses the fit above)
# For each op: permute a sample's diameters, predict its LPA field via that
# fit, and compare to the spatially-flipped original LPA field. Agreement
# validates (diameter permutation) x (field flip) jointly -- the one thing
# nothing else in this file verifies about PILLAR_ORDER_TRANSPOSED.
if USE_AUGMENTATION:
    log("\n=== AUGMENTATION CONSISTENCY CHECK ===")
    check_ids = train_idx[:8]
    worst = 0.0
    for op in AUG_OPS[1:]:
        p = diam_perm(op)
        d_t = tidy_diams_nm[check_ids][:, p]
        U_t = (u_features(d_t) - u_mean) / u_std
        pred = pca_reconstruct(linear_predict(W_null, U_t), lpa_mean, lpa_comps)
        truth = np.stack([field_op(reference_fields_up[i], op) for i in check_ids]).reshape(len(check_ids), -1)
        err = np.linalg.norm(pred - truth, axis=1) / np.linalg.norm(truth - lpa_mean, axis=1)
        log(f"  op '{op}': mean rel error = {100*err.mean():.2f}%")
        worst = max(worst, err.mean())
    if worst > AUG_VERIFY_TOL:
        log(f"Augmentation check FAILED (worst {100*worst:.1f}% > {100*AUG_VERIFY_TOL:.0f}%).")
        log("  Likely the pillar-index <-> grid-position assumption is wrong.")
        log(f"  Try PILLAR_ORDER_TRANSPOSED = {not PILLAR_ORDER_TRANSPOSED} and rerun. Augmentation DISABLED.")
        USE_AUGMENTATION = False
    else:
        log("Augmentation check passed.")


# 8. Residual PCA (basis from ORIGINAL training samples, matching v1)
log("\n=== RESIDUAL PCA ===")
res_mean, res_comps, res_ncomp = pca_fit(residual_matrix[train_idx])
log(f"Residual PCA components ({variance_threshold*100:.1f}%): {res_ncomp}")

C_res_val = pca_project(residual_matrix[val_idx], res_mean, res_comps)
ceiling = field_level_error(
    pca_reconstruct(C_res_val, res_mean, res_comps), residual_matrix[val_idx], res_mean
)
log(f"Known-coefficient ceiling (best any surrogate can do): {100*ceiling.mean():.2f}%")

# Build the (possibly augmented) training set of (diameters, residual field),
# plus a matching group-id array so CV can respect which rows are exact
# transforms of the same original sample.
if USE_AUGMENTATION:
    aug_d, aug_up, aug_group = [], [], []
    for op in AUG_OPS:
        p = diam_perm(op)
        aug_d.append(tidy_diams_nm[train_idx][:, p])
        aug_up.append(np.stack([field_op(residual_fields_up[i], op) for i in train_idx]))
        aug_group.append(train_idx)   # same original sample id, once per op
    d_train_nm = np.vstack(aug_d)
    residual_train_matrix = flatten_field(np.vstack(aug_up))
    train_groups = np.concatenate(aug_group)
    log(f"Augmented training set: {len(train_idx)} -> {d_train_nm.shape[0]} samples (x{len(AUG_OPS)})")
    log(f"  ({len(np.unique(train_groups))} independent groups for CV purposes, not "
        f"{d_train_nm.shape[0]} independent rows)")
else:
    d_train_nm = tidy_diams_nm[train_idx]
    residual_train_matrix = residual_matrix[train_idx]
    train_groups = train_idx.copy()
    log("Augmentation OFF: training on original samples only.")

d_val_nm = tidy_diams_nm[val_idx]
C_train = pca_project(residual_train_matrix, res_mean, res_comps)


# Feature sets
# d-space (v1 parity)
d_mu = d_train_nm.mean(axis=0, keepdims=True)
d_sd = d_train_nm.std(axis=0, keepdims=True)
Xd_train = (d_train_nm - d_mu) / d_sd
Xd_val = (d_val_nm - d_mu) / d_sd

# u-space
Uu_train_raw = u_features(d_train_nm)
Uu_val_raw = u_features(d_val_nm)
uu_mu = Uu_train_raw.mean(axis=0, keepdims=True)
uu_sd = Uu_train_raw.std(axis=0, keepdims=True)
uu_sd[uu_sd == 0] = 1.0
Xu_train = (Uu_train_raw - uu_mu) / uu_sd
Xu_val = (Uu_val_raw - uu_mu) / uu_sd


# u+d hybrid: u-features plus the raw diameters, appended directly. Tests
# whether giving the model d removes the (t,r) aliasing injectivity_check.py
# found (e.g. 70nm and 170nm pillars landing close together in u-space).
Uud_train_raw = np.hstack([Uu_train_raw, d_train_nm])
Uud_val_raw = np.hstack([Uu_val_raw, d_val_nm])
uud_mu = Uud_train_raw.mean(axis=0, keepdims=True)
uud_sd = Uud_train_raw.std(axis=0, keepdims=True)
uud_sd[uud_sd == 0] = 1.0
Xud_train = (Uud_train_raw - uud_mu) / uud_sd
Xud_val = (Uud_val_raw - uud_mu) / uud_sd


# u+d+coupling: u+d hybrid plus nearest-neighbor gap/product features (see
# section 5c). Tests whether explicit near-field coupling handles close the
# gap that u+d alone leaves against the residual-PCA ceiling.
Cp_train_raw = coupling_features(d_train_nm)
Cp_val_raw = coupling_features(d_val_nm)
Uudc_train_raw = np.hstack([Uud_train_raw, Cp_train_raw])
Uudc_val_raw = np.hstack([Uud_val_raw, Cp_val_raw])
uudc_mu = Uudc_train_raw.mean(axis=0, keepdims=True)
uudc_sd = Uudc_train_raw.std(axis=0, keepdims=True)
uudc_sd[uudc_sd == 0] = 1.0
Xudc_train = (Uudc_train_raw - uudc_mu) / uudc_sd
Xudc_val = (Uudc_val_raw - uudc_mu) / uudc_sd


# t-only: drop r entirely, keeping just the transmission coefficient. Tests
# whether r(d) is worth keeping now that only the up-monitor residual is
# modeled (r drove the down-monitor's LPA field, which is gone).
Ut_train_raw = Uu_train_raw[:, :18]   # [Re t_1..9, Im t_1..9]
Ut_val_raw = Uu_val_raw[:, :18]
ut_mu = Ut_train_raw.mean(axis=0, keepdims=True)
ut_sd = Ut_train_raw.std(axis=0, keepdims=True)
ut_sd[ut_sd == 0] = 1.0
Xt_train = (Ut_train_raw - ut_mu) / ut_sd
Xt_val = (Ut_val_raw - ut_mu) / ut_sd


log(f"Feature dims: d-space {Xd_train.shape[1]}, u-space {Xu_train.shape[1]}, "
    f"u+d {Xud_train.shape[1]}, u+d+coupling {Xudc_train.shape[1]}, t-only {Xt_train.shape[1]}")

# 9. Per-mode regressions (all CV loops now GROUPED — see section 5b)
def rbf_kernel(X, Z, ell):
    X2 = np.sum((X / ell) ** 2, 1)
    Z2 = np.sum((Z / ell) ** 2, 1)
    r2 = X2[:, None] - 2 * (X / ell) @ (Z / ell).T + Z2[None, :]
    return np.exp(-0.5 * r2)


def rbf_fit_predict(Xtr, Ctr, Xva, ells, lambdas, groups=None, k=5, seed=0, max_centers=1500, label="rbf"):
    """Per-mode isotropic-RBF ridge; per-mode (ell, lambda) via k-fold CV.
    Centers = (subsampled) training points. `groups` as in ridge_fit_predict.

    During CV, each fold's kernel centers are subsampled from that fold's
    TRAINING rows only (never the held-out rows) -- otherwise a held-out
    point's own location could appear as a basis center, leaking test-point
    location information into the CV score independent of the grouped-fold
    label leakage fix in section 5b. The final (post-CV) fit still uses
    centers from the full training set, since there is no held-out data left
    to leak from at that point."""
    n = Xtr.shape[0]
    if groups is None:
        groups = np.arange(n)
    rng_ = np.random.default_rng(seed)
    folds = grouped_folds(groups, k=k, seed=seed)
    n_modes = Ctr.shape[1]
    pred = np.empty((Xva.shape[0], n_modes), dtype=complex)
    chosen = []
    t_start = time.time()

    stage(f"    {label}: precomputing per-fold kernels (centers from train-fold rows only) "
          f"for {len(ells)} lengthscales x {k} folds...")
    fold_tr, fold_te, fold_Phi_tr, fold_Phi_te = [], [], [], []
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[q] for q in range(k) if q != i])
        fold_tr.append(tr)
        fold_te.append(te)
        c_i = Xtr[tr] if len(tr) <= max_centers else Xtr[tr][rng_.choice(len(tr), max_centers, replace=False)]
        fold_Phi_tr.append({e: rbf_kernel(Xtr[tr], c_i, e) for e in ells})
        fold_Phi_te.append({e: rbf_kernel(Xtr[te], c_i, e) for e in ells})
        
    centers = Xtr if n <= max_centers else Xtr[rng_.choice(n, max_centers, replace=False)]
    Phi_full = {e: rbf_kernel(Xtr, centers, e) for e in ells}
    Phi_val = {e: rbf_kernel(Xva, centers, e) for e in ells}
    stage(f"    {label}: kernels done ({time.time()-t_start:.1f}s); "
          f"CV grid = {len(ells)} ells x {len(lambdas)} lambdas x {k} folds per mode")
    t_fit = time.time()
    for j in range(n_modes):
        best = (np.inf, None, None)
        for e in ells:
            for lam in lambdas:
                errs = []
                for i in range(k):
                    tr, te = fold_tr[i], fold_te[i]
                    Phi_tr_i = fold_Phi_tr[i][e]
                    Phi_te_i = fold_Phi_te[i][e]
                    G = Phi_tr_i.T @ Phi_tr_i + lam * np.eye(Phi_tr_i.shape[1])
                    w = np.linalg.solve(G, Phi_tr_i.T @ Ctr[tr, j])
                    err = np.linalg.norm(Phi_te_i @ w - Ctr[te, j]) / max(np.linalg.norm(Ctr[te, j]), 1e-30)
                    errs.append(err)
                m = np.mean(errs)
                if m < best[0]:
                    best = (m, e, lam)
        _, e, lam = best
        chosen.append((e, lam))
        G = Phi_full[e].T @ Phi_full[e] + lam * np.eye(centers.shape[0])
        w = np.linalg.solve(G, Phi_full[e].T @ Ctr[:, j])
        pred[:, j] = Phi_val[e] @ w
        el = time.time() - t_fit
        stage(f"    {label}: mode {j+1}/{n_modes} done "
              f"(cv_err {best[0]:.3f}, ell {e:.2f}, lam {lam:.1e}; "
              f"{el:.1f}s elapsed, ETA {el/(j+1)*(n_modes-j-1)/60:.1f} min)")
    return pred, chosen


LAMBDAS = 10.0 ** np.arange(-8, 3.0)
ELLS = 10.0 ** np.linspace(-0.7, 2.3, 10) # Extended to avoid CV hitting the edge of the grid for some modes

log("\n=== FITTING SURROGATES (per-mode, grouped CV) ===")
models = {}


def summarize_hp(label, hp):
    """`hp` is a list of (ell, lambda) chosen per PCA mode -- previously
    computed and discarded. If CV keeps landing on a grid edge for some
    mode, that mode's fit is capped by the grid, not by a genuine optimum;
    surfacing that here instead of silently dropping rbf_*_hp."""
    ells_chosen = [e for e, _ in hp]
    lams_chosen = [l for _, l in hp]
    log(f"  {label} hyperparams: ell in [{min(ells_chosen):.2f}, {max(ells_chosen):.2f}], "
        f"lambda in [{min(lams_chosen):.1e}, {max(lams_chosen):.1e}] across {len(hp)} modes")
    if min(ells_chosen) == ELLS[0] or max(ells_chosen) == ELLS[-1]:
        log(f"    NOTE: {label} hit the edge of the ELLS grid for at least one mode -- consider widening ELLS.")
    if min(lams_chosen) == LAMBDAS[0] or max(lams_chosen) == LAMBDAS[-1]:
        log(f"    NOTE: {label} hit the edge of the LAMBDAS grid for at least one mode -- consider widening LAMBDAS.")


stage("  RBF (d-space)...")
models["RBF (d)"], rbf_d_hp = rbf_fit_predict(Xd_train, C_train, Xd_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-d")
summarize_hp("RBF (d)", rbf_d_hp)
stage("  RBF (u-space)...")
models["RBF (u)"], rbf_u_hp = rbf_fit_predict(Xu_train, C_train, Xu_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-u")
summarize_hp("RBF (u)", rbf_u_hp)
stage("  RBF (u+d hybrid)...")
models["RBF (u+d)"], rbf_ud_hp = rbf_fit_predict(Xud_train, C_train, Xud_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-ud")
summarize_hp("RBF (u+d)", rbf_ud_hp)
stage("  RBF (u+d+coupling)...")
models["RBF (u+d+coupling)"], rbf_udc_hp = rbf_fit_predict(Xudc_train, C_train, Xudc_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-udc")
summarize_hp("RBF (u+d+coupling)", rbf_udc_hp)
stage("  RBF (t only)...")
models["RBF (t only)"], rbf_t_hp = rbf_fit_predict(Xt_train, C_train, Xt_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-t")
summarize_hp("RBF (t only)", rbf_t_hp)

# Baselines
models["Predict mean"] = np.zeros_like(C_res_val)  # zero coefficients == train mean


# 10. Results: summary table, per-mode plot, field maps
log("\n=== VALIDATION RESULTS (field-level error, v1 metric, up monitor only) ===")
log(f"{'Model':>20} | {'mean err %':>10} | {'median %':>9}")
log("-" * 45)
results = {}
for name, C_pred in models.items():
    recon = pca_reconstruct(C_pred, res_mean, res_comps)
    err = field_level_error(recon, residual_matrix[val_idx], res_mean)
    results[name] = err
    log(f"{name:>20} | {100*err.mean():>9.2f}% | {100*np.median(err):>8.2f}%")
log("-" * 45)
log(f"{'Ceiling (true C)':>20} | {100*ceiling.mean():>9.2f}% | {100*np.median(ceiling):>8.2f}%")
log("(100% == predicting the training mean; v1 scored Linear 89.4 / RBF 86.7 / MLP 98.3 on this metric)")
log("(down monitor dropped entirely -- up monitor only, see section 1)")
log("(CV used to select hyperparameters above is GROUPED by original sample -- see section 5b -- "
    "so these numbers should not benefit from the augmentation-leak that inflated earlier ungrouped runs)")

# 13. Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")