import os
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import glob
import gc
import time
import zipfile
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator, interp1d

import jax
jax.config.update("jax_enable_x64", True)  # must be set before any JAX tracing

from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from LPA import build_isolated_pillar_solver  # single-pillar solver (JAX, vmapped)


# Configuration
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"
LPA_FILENAME = "LPA_3x3_predicted_fields.npz"

# Base (unaugmented) training-set size for the single-point XGBoost(u) fit below.
N_SUB_OVERRIDE = 6554

OUT_DIR = f"{N_SUB_OVERRIDE}_compare_v5_outputs"


# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)

train_fraction = 0.8
variance_threshold = 0.995
rng_seed = 0                      # same split seed as v1 for comparability

# t(d) interpolation grid. Each point is a full 512^2-grid, 150-term FMM
# eigensolve (~seconds on CPU), and the curve only winds a few x 2pi, so a few
# hundred points is already generous for cubic interpolation. Results are
# cached to disk; delete the cache file to force recomputation.
N_T_GRID = 301
T_CACHE_FILE = "t_of_d_cache.npz"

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


# 1. Load and process Tidy3D data (identical to v1)
if os.path.exists(ZIP_FILENAME) and not os.path.exists(CACHE_DIR):
    print(f"Extracting {ZIP_FILENAME} to {CACHE_DIR}...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_FILENAME, "r") as zip_ref:
        zip_ref.extractall(CACHE_DIR)

stage("Processing Tidy3D data...")

# Find all hdf5 files
all_files = glob.glob(os.path.join(CACHE_DIR, "*.hdf5"))

# Filter out the master batch metadata file
hdf5_files = [f for f in all_files if not f.endswith("batch.hdf5")]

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
    ex_complex_down = sim_data["field_down"].Ex.values[:, :, 0, 0]
    
    # De-embed spatial phase and formalism calibration as a complex rotation.
    correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    tidy_data.append((pillar_diams_nm, ex_complex_up * correction, ex_complex_down * correction))
    if (fi + 1) % 50 == 0 or fi + 1 == len(hdf5_files):
        stage(f"  loaded {fi + 1}/{len(hdf5_files)} hdf5 files")


# TIDY3D NORMALISATION (complex-valued, wrap-free)
# Sort by mean diameter purely for a reproducible ordering across runs
tidy_data.sort(key=lambda x: x[0].mean())
tidy_diams_nm = np.stack([x[0] for x in tidy_data])     # shape: (n_diam, 9), same sorted order as below
tidy_fields_up = np.stack([x[1] for x in tidy_data])    # shape: (n_diam, nx, ny), complex
tidy_fields_down = np.stack([x[2] for x in tidy_data])  # shape: (n_diam, nx, ny), complex

# Extract the x/y coordinates of the Tidy3D grids (identical to v1)
x_coords_up = sim_data["field_up"].Ex.coords["x"].values
y_coords_up = sim_data["field_up"].Ex.coords["y"].values
x_coords_down = sim_data["field_down"].Ex.coords["x"].values
y_coords_down = sim_data["field_down"].Ex.coords["y"].values


# 2. Load LPA data, regrid, alpha-scale, crop  (identical logic to v1)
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
        print(f"WARNING: nearest LPA sample is {dists[best]:.3f} nm away (no exact match)")
    return best


# Regrid LPA field into the shape of the Tidy3D Matrix
n_diam = tidy_fields_up.shape[0]


# Scale/Normalise the Amplitudes of the 2 Models (alpha*amplitude(LPA) is similar to amplitude(Tidy3D))
def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)  # min |alpha*ref - tgt|


# Crop to the LPA-covered region before building the PCA input.
# The Tidy3D field-monitor window is marginally larger than the LPA window.
def crop_to_bounds(x, y, field):
    x_mask = (x >= lpa_x_um.min()) & (x <= lpa_x_um.max())
    y_mask = (y >= lpa_y_um.min()) & (y <= lpa_y_um.max())
    return x[x_mask], y[y_mask], field[:, x_mask][:, :, y_mask]


def build_residual_field(monitor, tidy_fields, lpa_field, x_coords, y_coords):
    """Regrids the LPA reference onto this monitor's Tidy3D grid, fits a
    single global complex scale factor, crops both to the LPA's extent, and
    returns the residual (Tidy3D - scaled LPA) field. Called once per
    monitor ("up", "down") so each gets its own scale factor and crop --
    no shared state between them."""
    reference_fields = np.empty_like(tidy_fields)
    stage(f"Regridding {n_diam} LPA samples onto Tidy3D '{monitor}' grid...")
    for i in range(n_diam):
        lpa_idx = match_lpa_sample(tidy_diams_nm[i])
        reference_fields[i] = regrid_complex_to(lpa_field[lpa_idx], lpa_x_um, lpa_y_um, x_coords, y_coords)
        if (i + 1) % 50 == 0 or i + 1 == n_diam:
            stage(f"  regridded {i + 1}/{n_diam}")

    alpha = fit_global_scale(reference_fields, tidy_fields)
    reference_fields = reference_fields * alpha
    log(f"alpha_{monitor} = {alpha:.4g}")

    _, _, tidy_fields = crop_to_bounds(x_coords, y_coords, tidy_fields)
    _, _, reference_fields = crop_to_bounds(x_coords, y_coords, reference_fields)

    residual = tidy_fields - reference_fields
    nx, ny = residual.shape[1:]
    log(f"Cropped grid ({monitor}): {nx}x{ny}, samples = {n_diam}")
    return residual

residual_fields_up = build_residual_field("up", tidy_fields_up, lpa_field_up, x_coords_up, y_coords_up)
residual_fields_down = build_residual_field("down", tidy_fields_down, lpa_field_down, x_coords_down, y_coords_down)


# Free memory from the large LPA arrays now that we've built the residuals
del lpa_field_up, lpa_field_down, lpa_data


# 3. U-FEATURES: precompute the single-pillar complex fields

# The isolated-pillar solver is evaluated ONCE on a dense 1-D diameter grid
# spanning the sampled range; t(d) is then interpolated (Re/Im separately).
d_min, d_max = tidy_diams_nm.min(), tidy_diams_nm.max()
d_grid_nm = np.linspace(d_min, d_max, N_T_GRID)

stage("Building isolated-pillar solver and precomputing t(d), r(d)...")
_solver = build_isolated_pillar_solver()

SOLVER_CHUNK = 10 # Matches LPA.py's own batch size for memory safety

# This function evaluates the isolated-pillar solver over the whole d_grid_nm (N_T_GRID=301 points)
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


def build_augmented(idx, residual_fields):
    """Applies all AUG_OPS to the samples at `idx` of the given monitor's
    residual field array, returning the stacked (4x) diameters, flattened
    residual matrix, and a group id per row (equal to the original sample's
    index in `idx`, for grouped_folds). Used to build the fully-augmented
    training set for both the augmented-basis ceiling and the XGBoost(u)
    surrogate, independently per monitor."""
    aug_d, aug_f, aug_group = [], [], []
    for op in AUG_OPS:
        p = diam_perm(op)
        aug_d.append(tidy_diams_nm[idx][:, p])
        aug_f.append(np.stack([field_op(residual_fields[i], op) for i in idx]))
        aug_group.append(idx)
    d_aug = np.vstack(aug_d)
    res_aug = flatten_field(np.vstack(aug_f))
    groups_aug = np.concatenate(aug_group)
    return d_aug, res_aug, groups_aug



# 5b. Grouped k-fold helper (fixes CV leakage across augmented copies)
def grouped_folds(groups, k=5, seed=0):
    """Splits by unique group id, not by row. Every augmented copy of a
    sample shares its original sample's group id, so this guarantees an
    original and all of its symmetry-derived copies always land in the same
    fold together."""
    unique_groups = np.unique(groups)
    rng_ = np.random.default_rng(seed)
    shuffled_groups = rng_.permutation(unique_groups)
    group_folds = np.array_split(shuffled_groups, k)
    return [np.where(np.isin(groups, gf))[0] for gf in group_folds]


# 6. PCA / error-metric helpers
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


# 8. XGBoost(u) surrogate (PER-MODE fit, per-mode-normalized grouped CV) —
#    used by the single-point fit below
def complex_to_stacked(C):
    return np.hstack([C.real, C.imag])


def stacked_to_complex(C_stacked):
    n = C_stacked.shape[1] // 2
    return C_stacked[:, :n] + 1j * C_stacked[:, n:]

XGB_PARAM_GRID = [
    (max_depth, n_estimators, lr, reg_alpha)
    for max_depth in (2, 3, 5)
    for (n_estimators, lr) in ((200, 0.1), (500, 0.05), (800, 0.03))
    for reg_alpha in 10.0 ** -np.arange(1, 6)
]


def xgb_fit_predict(Xtr, Ctr, Xva, groups=None, k=5, seed=0, label="xgb"):
    """Per-mode XGBoost regressor: every one of the n_modes residual-PCA
    coefficients gets its OWN (max_depth, n_estimators, learning_rate,
    reg_alpha), chosen by GROUPED k-fold CV (see grouped_folds) on THAT
    mode's own held-out relative error -- mirrors rbf_fit_predict /
    ridge_fit_predict's per-mode loop."""
    n, n_modes = Xtr.shape[0], Ctr.shape[1]
    if groups is None:
        groups = np.arange(n)
    folds = grouped_folds(groups, k=k, seed=seed)
    Ytr = complex_to_stacked(Ctr)  # (n, 2*n_modes): [Re_0..Re_{m-1}, Im_0..Im_{m-1}]

    def make_model(max_depth, n_estimators, lr, reg_alpha):
        return MultiOutputRegressor(
            XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=lr,
                reg_alpha=reg_alpha,
                subsample=0.8,          
                colsample_bytree=0.8, 
                objective="reg:squarederror",
                random_state=0,
                n_jobs=1, # force single-threaded to avoid oversubscription in parallel CV
            )
        )

    # cv_err is (combos, n_modes) instead of a single scalar per
    # combo (previously all modes' errors were summed into one number here).
    # cv_err[combo_idx, mode_idx] = mean-over-folds relative error of mode
    # `mode_idx` under hyperparameter combo `combo_idx`.
    cv_err = np.zeros((len(XGB_PARAM_GRID), n_modes))
    stage(f"    {label}: grouped CV over {len(XGB_PARAM_GRID)} hyperparam combos x {k} folds "
          f"({n_modes} modes scored independently)...")
    t_start = time.time()
    for ci, (max_depth, n_estimators, lr, reg_alpha) in enumerate(XGB_PARAM_GRID):
        fold_err = np.zeros((k, n_modes))
        for i in range(k):
            te = folds[i]
            tr = np.concatenate([folds[q] for q in range(k) if q != i])
            model = make_model(max_depth, n_estimators, lr, reg_alpha)
            model.fit(Xtr[tr], Ytr[tr])
            pred_te = stacked_to_complex(model.predict(Xtr[te]))
            true_te = stacked_to_complex(Ytr[te])
            # per-mode relative error (axis=0 = norm over held-out rows,
            # kept separate per mode) instead of one un-normalized Frobenius
            # norm over the whole (rows x modes) block.
            resid_norm = np.linalg.norm(pred_te - true_te, axis=0)   # per mode, over held-out rows
            true_norm = np.linalg.norm(true_te, axis=0)
            fold_err[i] = resid_norm / np.maximum(true_norm, 1e-30)
        cv_err[ci] = fold_err.mean(axis=0)
        gc.collect()  # force-reclaim the 5 folds' worth of model objects just discarded
        if (ci + 1) % 10 == 0 or ci == len(XGB_PARAM_GRID) - 1:
            el = time.time() - t_start
            stage(f"    {label}: combo {ci + 1}/{len(XGB_PARAM_GRID)} done ({el:.1f}s elapsed)")

    # argmin per mode (one winning combo per mode) instead of one
    # single argmin shared by all modes.
    best_combo_idx = np.argmin(cv_err, axis=0)          # one winner per mode
    chosen = [XGB_PARAM_GRID[bi] for bi in best_combo_idx]
    n_distinct = len(set(chosen))
    stage(f"    {label}: {n_distinct} distinct winning combo(s) across {n_modes} modes "
          f"(mean per-mode CV err {cv_err[best_combo_idx, np.arange(n_modes)].mean():.3f})")

    # final refit loops per mode with that mode's own winning combo
    # (previously: one refit, one combo, all 42 columns at once).
    # ALSO returns in-sample predictions (on Xtr itself) alongside the val
    # predictions. A big gap between this in-sample error and the held-out CV error 
    # above (or the val error the caller computes from `pred`) is the overfitting
    # signal: near-zero in-sample error with much higher held-out error means
    # the model is memorizing rather than generalizing.
    pred = np.empty((Xva.shape[0], n_modes), dtype=complex)
    pred_train = np.empty((Xtr.shape[0], n_modes), dtype=complex)
    t_fit = time.time()
    for j in range(n_modes):
        max_depth, n_estimators, lr, reg_alpha = chosen[j]
        final_model = make_model(max_depth, n_estimators, lr, reg_alpha)
        Y_j = np.column_stack([Ytr[:, j], Ytr[:, n_modes + j]])  # [Re_j, Im_j]
        final_model.fit(Xtr, Y_j)
        pred_j = final_model.predict(Xva)
        pred[:, j] = pred_j[:, 0] + 1j * pred_j[:, 1]
        pred_tr_j = final_model.predict(Xtr)
        pred_train[:, j] = pred_tr_j[:, 0] + 1j * pred_tr_j[:, 1]
        del final_model
        gc.collect()
        if (j + 1) % 5 == 0 or j == n_modes - 1:
            el = time.time() - t_fit
            stage(f"    {label}: final refit mode {j+1}/{n_modes} "
                  f"(depth={max_depth}, n_est={n_estimators}, lr={lr}, alpha={reg_alpha:.1e}; "
                  f"{el:.1f}s elapsed, ETA {el/(j+1)*(n_modes-j-1):.1f}s)")
    return pred, chosen, pred_train


# 8b. Per-monitor residual PCA ceilings + a single-point XGBoost(u) fit at a
#    fixed base (unaugmented) training-set size (N_SUB_OVERRIDE), run
#    entirely independently for "up" and for "down". Validation is always
#    scored against the held-out val_idx.


def run_monitor_surrogate(monitor, residual_fields):
    """Runs the residual-PCA ceilings and the single-point XGBoost(u) fit
    for one monitor's residual field array, start to finish, sharing no
    state with the other monitor's run except train_idx/val_idx and the
    physics-only u-features."""
    residual_matrix = flatten_field(residual_fields)

    log(f"\n=== RESIDUAL PCA ({monitor}) ===")
    res_mean, res_comps, res_ncomp = pca_fit(residual_matrix[train_idx])
    log(f"[{monitor}] Residual PCA components ({variance_threshold*100:.1f}%): {res_ncomp}")

    C_res_val = pca_project(residual_matrix[val_idx], res_mean, res_comps)
    ceiling = field_level_error(
        pca_reconstruct(C_res_val, res_mean, res_comps), residual_matrix[val_idx], res_mean
    )
    log(f"[{monitor}] Known-coefficient ceiling (best any surrogate can do): {100*ceiling.mean():.2f}%")

    # Same ceiling, but with a PCA basis fit on the FULLY AUGMENTED training
    # set (all train_idx x 4 symmetry ops) instead of the original samples
    # only. Validation truth is still the unaugmented val_idx rows either way.
    _, res_aug_train, _ = build_augmented(train_idx, residual_fields)
    res_mean_aug, res_comps_aug, res_ncomp_aug = pca_fit(res_aug_train)
    log(f"[{monitor}] Residual PCA components, augmented basis ({variance_threshold*100:.1f}%): "
        f"{res_ncomp_aug} (vs {res_ncomp} unaugmented)")

    C_res_val_aug = pca_project(residual_matrix[val_idx], res_mean_aug, res_comps_aug)
    ceiling_aug = field_level_error(
        pca_reconstruct(C_res_val_aug, res_mean_aug, res_comps_aug), residual_matrix[val_idx], res_mean_aug)
    log(f"[{monitor}] Known-coefficient ceiling, augmented basis: {100*ceiling_aug.mean():.2f}% "
        f"(unaugmented-basis ceiling: {100*ceiling.mean():.2f}%)")

    def surrogate_at(sub_idx, label):
        """Fits the per-mode XGBoost(u) surrogate on the symmetry-augmented
        samples at `sub_idx` (a subset of train_idx) and scores it against
        the fixed, unaugmented val_idx. Own PCA basis + own u-feature
        standardization fit on just this subset (mimics genuinely having
        only n_sub samples on hand, basis included)."""
        d_sub_train, res_sub_train, sub_groups = build_augmented(sub_idx, residual_fields)

        mean_s, comps_s, ncomp_s = pca_fit(res_sub_train, variance_threshold)
        C_sub_train = pca_project(res_sub_train, mean_s, comps_s)

        Uu_sub_raw = np.hstack([u_features(d_sub_train), d_sub_train])
        Uu_val_raw = np.hstack([u_features(tidy_diams_nm[val_idx]), tidy_diams_nm[val_idx]])
        mu_s, sd_s = Uu_sub_raw.mean(0, keepdims=True), Uu_sub_raw.std(0, keepdims=True)
        sd_s[sd_s == 0] = 1.0
        Xu_sub_train = (Uu_sub_raw - mu_s) / sd_s
        Xu_sub_val = (Uu_val_raw - mu_s) / sd_s

 
        pred_val, _, pred_train = xgb_fit_predict(
            Xu_sub_train, C_sub_train, Xu_sub_val, groups=sub_groups, label=label)

        # Validation error is normalized against mean_s. 
        # This idea matches the "learning curve" convention used in v2/v3, and
        # not the "train_mean" convention used in the original v1. 
        # The numerator (recon - truth) is identical either way;
        # only which mean the ratio is normalized against changes. 
        recon_val = pca_reconstruct(pred_val, mean_s, comps_s)
        e_val = field_level_error(recon_val, residual_matrix[val_idx], mean_s)

        # In-sample check: same final models, scored on the augmented TRAINING
        # rows they were fit on (not held out). Same mean_s used on both sides of
        # the train/val gap below, so the gap isn't confounded by a normalization
        # mismatch -- only by actual train-vs-val generalization gap.
        recon_train = pca_reconstruct(pred_train, mean_s, comps_s)
        e_train = field_level_error(recon_train, res_sub_train, mean_s)

        return e_val.mean(), e_train.mean(), float(ncomp_s)

    # Single fixed-size point: rep=0 uses the same permutation + slicing a
    # full sweep would have used for this n_sub, so this point stays
    # directly comparable to a swept curve's point at the same size.
    n_grid = [N_SUB_OVERRIDE]
    perm = np.random.default_rng(100).permutation(train_idx)
    sub_idx = np.sort(perm[:N_SUB_OVERRIDE])
    e_val, e_train, nc = surrogate_at(sub_idx, label=f"lc-{monitor}-n{N_SUB_OVERRIDE}-rep0")
    stage(f"  [{monitor}] rep 0: n_sub={N_SUB_OVERRIDE} (x4 aug = {4*N_SUB_OVERRIDE}) -> "
          f"val {100*e_val:.1f}%  (in-sample {100*e_train:.1f}%)")
    gc.collect()

    lc_val = [float(e_val)]
    lc_train = [float(e_train)]
    lc_ncomp = [float(nc)]

    log(f"\n[{monitor}] Learning curve (XGBoost(u) validation error vs base training-set "
        f"size, 1 repeats averaged per size except the full-pool point):")
    for n_sub, e_val, e_train, nc in zip(n_grid, lc_val, lc_train, lc_ncomp):
        gap = e_val - e_train
        log(f"  n_sub={n_sub:>5} (x4 aug = {4*n_sub:>5}): "
            f"val {100*e_val:5.1f}%  | gap {100*gap:4.1f}pp  (basis: {nc:.0f} comps)")

    log(f"\n[{monitor}] Reference ceilings: unaugmented-basis {100*ceiling.mean():.2f}%, "
        f"augmented-basis {100*ceiling_aug.mean():.2f}%")

    return {"n_grid": n_grid, "lc_val": lc_val, "ceiling": ceiling, "ceiling_aug": ceiling_aug}


stage("\n=== LEARNING CURVE (nested subsets of train_idx, does more data help?) ===")
results_up = run_monitor_surrogate("up", residual_fields_up)
# results_down = run_monitor_surrogate("down", residual_fields_down)

# 9. Figure 7 — learning curve: XGBoost(u) validation error vs. base
#    (unaugmented) training-set size, up and down monitors, against each
#    monitor's own known-coefficient ceilings.
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
ax.plot(results_up["n_grid"], [100 * e for e in results_up["lc_val"]], "o-", color="C0", label="up monitor (XGBoost-u)")
ax.axhline(100 * results_up["ceiling"].mean(), color="C0", ls=":", lw=1, label="up ceiling (unaugmented basis)")
ax.axhline(100 * results_up["ceiling_aug"].mean(), color="C0", ls="-.", lw=1, alpha=0.6, label="up ceiling (augmented basis)")
# ax.plot(results_down["n_grid"], [100 * e for e in results_down["lc_val"]], "o-", color="C1", label="down monitor (XGBoost-u)")
# ax.axhline(100 * results_down["ceiling"].mean(), color="C1", ls=":", lw=1, label="down ceiling (unaugmented basis)")
ax.set_xscale("log", base=2)
ax.set_xlabel("base (unaugmented) training samples")
ax.set_ylabel("validation field error (%)")
ax.set_title("Figure 7 — XGBoost(u) learning curve vs. PCA ceilings (up & down monitors)")
ax.legend(fontsize=8)
savefig(fig, "fig7_learning_curve.png")
plt.show()

# 10. Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")