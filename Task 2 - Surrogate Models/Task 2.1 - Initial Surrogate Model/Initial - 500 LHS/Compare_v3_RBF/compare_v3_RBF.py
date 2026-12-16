import os
import glob
import time
import zipfile
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.optimize import minimize
import jax
jax.config.update("jax_enable_x64", True)  # must be set before any JAX tracing
from LPA import build_isolated_pillar_solver  # single-pillar solver (JAX, vmapped)

# Configuration
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"
LPA_FILENAME = "LPA_3x3_predicted_fields.npz"
OUT_DIR = "compare_v3_RBF_outputs"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)

train_fraction = 0.8
variance_threshold = 0.995
rng_seed = 0                      # same split seed as v1 for comparability

USE_AUGMENTATION = True           # auto-disabled if the consistency check fails
AUG_VERIFY_TOL = 0.05             # rel. error tolerance for augmentation check
RUN_ARD_DIAGNOSTIC = True         # joint ARD lengthscale printout (slow-ish)
RUN_DESIGN_QUALITY_CHECK = True   # is the training set i.i.d. random or space-filling (LHS-like)?
RUN_LEARNING_CURVE = True         # does error keep falling with more (independent) training data?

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
reference_fields_up = np.empty_like(tidy_fields_up)
reference_fields_down = np.empty_like(tidy_fields_down)
stage(f"Regridding {n_diam} LPA samples onto Tidy3D grids...")
for i in range(n_diam):
    lpa_idx = match_lpa_sample(tidy_diams_nm[i])
    reference_fields_up[i] = regrid_complex_to(lpa_field_up[lpa_idx], lpa_x_um, lpa_y_um, x_coords_up, y_coords_up)
    reference_fields_down[i] = regrid_complex_to(lpa_field_down[lpa_idx], lpa_x_um, lpa_y_um, x_coords_down, y_coords_down)
    if (i + 1) % 50 == 0 or i + 1 == n_diam:
        stage(f"  regridded {i + 1}/{n_diam}")


# Scale/Normalise the Amplitudes of the 2 Models (alpha*amplitude(LPA) is similar to amplitude(Tidy3D))
def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)  # min |alpha*ref - tgt|


alpha_up = fit_global_scale(reference_fields_up, tidy_fields_up)
alpha_down = fit_global_scale(reference_fields_down, tidy_fields_down)
reference_fields_up *= alpha_up
reference_fields_down *= alpha_down
log(f"alpha_up = {alpha_up:.4g}, alpha_down = {alpha_down:.4g}")


# Crop to the LPA-covered region before building the PCA input.
# The Tidy3D field-monitor window is marginally larger than the LPA window.
def crop_to_bounds(x, y, field):
    x_mask = (x >= lpa_x_um.min()) & (x <= lpa_x_um.max())
    y_mask = (y >= lpa_y_um.min()) & (y <= lpa_y_um.max())
    return x[x_mask], y[y_mask], field[:, x_mask][:, :, y_mask]


_, _, tidy_fields_up = crop_to_bounds(x_coords_up, y_coords_up, tidy_fields_up)
x_coords_up, y_coords_up, reference_fields_up = crop_to_bounds(x_coords_up, y_coords_up, reference_fields_up)
_, _, tidy_fields_down = crop_to_bounds(x_coords_down, y_coords_down, tidy_fields_down)
x_coords_down, y_coords_down, reference_fields_down = crop_to_bounds(x_coords_down, y_coords_down, reference_fields_down)

# Redundancy (residual) matrix: Tidy3D - LPA
residual_fields_up = tidy_fields_up - reference_fields_up
residual_fields_down = tidy_fields_down - reference_fields_down
nx_up, ny_up = residual_fields_up.shape[1:]
nx_dn, ny_dn = residual_fields_down.shape[1:]
log(f"Cropped grids: up {nx_up}x{ny_up}, down {nx_dn}x{ny_dn}, samples = {n_diam}")

# Grid symmetry check (needed for clean coordinate flips in augmentation)
# coords and coords[::-1] should be symmetric about 0 (coords[i] = - coords[-1-i])
def grid_asymmetry(coords):
    return float(np.max(np.abs(coords + coords[::-1])))

for label, c in [("x_up", x_coords_up), ("y_up", y_coords_up), ("x_dn", x_coords_down), ("y_dn", y_coords_down)]:
    asym = grid_asymmetry(c)
    if asym > 1e-3:
        log(f"WARNING: grid {label} asymmetric about 0 by {asym:.4g} um; flips will incur sub-pixel error")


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


# --- "The culprit" plot: how fast do t and r wind over the sampled range? ---
phase_unwrapped = np.unwrap(np.angle(t_grid))
winding_2pi = (phase_unwrapped.max() - phase_unwrapped.min()) / (2 * np.pi)
r_phase_unwrapped = np.unwrap(np.angle(r_grid))
r_winding_2pi = (r_phase_unwrapped.max() - r_phase_unwrapped.min()) / (2 * np.pi)
log(f"t(d) phase span over [{d_min:.1f}, {d_max:.1f}] nm: {winding_2pi:.2f} x 2pi")
log(f"r(d) phase span over [{d_min:.1f}, {d_max:.1f}] nm: {r_winding_2pi:.2f} x 2pi")

fig, axes = plt.subplots(2, 3, figsize=(16, 8), dpi=120)
sample_t = t_of_d(tidy_diams_nm.ravel())
sample_r = r_of_d(tidy_diams_nm.ravel())
for row, (grid, phase_u, span, sample, name) in enumerate([
        (t_grid, phase_unwrapped, winding_2pi, sample_t, "t"),
        (r_grid, r_phase_unwrapped, r_winding_2pi, sample_r, "r")]):
    axes[row, 0].plot(d_grid_nm, np.abs(grid))
    axes[row, 0].set_xlabel("diameter (nm)"); axes[row, 0].set_ylabel(f"|{name}|")
    axes[row, 0].set_title(f"Single-pillar |{name}(d)|")
    axes[row, 1].plot(d_grid_nm, phase_u / np.pi)
    axes[row, 1].set_xlabel("diameter (nm)"); axes[row, 1].set_ylabel(f"arg {name} / pi (unwrapped)")
    axes[row, 1].set_title(f"arg {name}(d): winds {span:.2f} x 2pi")
    axes[row, 2].plot(grid.real, grid.imag, lw=0.8)
    axes[row, 2].scatter(sample.real, sample.imag, s=4, alpha=0.3, color="crimson", label="sampled pillars")
    axes[row, 2].set_xlabel(f"Re {name}"); axes[row, 2].set_ylabel(f"Im {name}")
    axes[row, 2].set_title(f"{name}(d) trajectory in complex plane")
    axes[row, 2].legend(); axes[row, 2].set_aspect("equal")
fig.suptitle("Figure 1 — single-pillar response over the sampled diameter range "
              "(top: t, drives up-monitor LPA field; bottom: r, drives down-monitor)")
savefig(fig, "fig1_t_of_d_winding.png")
plt.show()

# 3b. Design quality check: was the training set drawn i.i.d. uniform per
#     pillar, or is it already a space-filling design?
#     This matters directly for whether generating MORE samples of
#     the same kind would help: LHS/Sobol give much better marginal AND
#     pairwise coverage per sample than plain i.i.d. random, which is exactly
#     the coverage that matters if pairwise coupling dominates (as the Quad
#     ridge vs Linear gap in Figure 2 suggests it does). Tested empirically
#     against many synthetic i.i.d.-random designs of the same size, rather
#     than assumed from a theoretical formula.

if RUN_DESIGN_QUALITY_CHECK:
    stage("Checking sampling-design quality (i.i.d. random vs space-filling)...")

    def design_stats(D):
        """D: (n, p) array. Returns (mean per-axis gap coefficient-of-variation,
        mean nearest-neighbor distance in per-axis-normalized space).
        Gap-CV is the DECISIVE metric: i.i.d. uniform sampling gives per-axis
        gaps with CV near 1 (order-statistic gaps are approx. Exponential),
        while stratified designs (LHS/Sobol) force much smaller per-axis
        gap-CV by construction. NN-distance is reported as a SECONDARY,
        weaker signal only: vanilla LHS guarantees good 1-D marginal
        coverage but not joint high-dimensional spread, so at p=9 dims it
        often does NOT show a large NN-distance improvement over i.i.d.
        random even when gap-CV clearly does (verified against a synthetic
        LHS control before trusting this in the verdict below)."""
        n, p = D.shape
        cvs = []
        for j in range(p):
            s = np.sort(D[:, j])
            gaps = np.diff(s)
            cvs.append(gaps.std() / gaps.mean() if gaps.mean() > 0 else np.nan)
        gap_cv = float(np.mean(cvs))
        rng_ax = D.max(axis=0) - D.min(axis=0)
        rng_ax[rng_ax == 0] = 1.0
        Dn = (D - D.min(axis=0)) / rng_ax
        diffs = Dn[:, None, :] - Dn[None, :, :]
        dist = np.sqrt(np.sum(diffs ** 2, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_nn = float(dist.min(axis=1).mean())
        return gap_cv, min_nn

    real_cv, real_nn = design_stats(tidy_diams_nm)

    n_null = 200
    null_cvs, null_nns = [], []
    rng_null = np.random.default_rng(7)
    lo, hi = tidy_diams_nm.min(axis=0), tidy_diams_nm.max(axis=0)
    for _ in range(n_null):
        Dr = rng_null.uniform(lo, hi, size=tidy_diams_nm.shape)
        cv_r, nn_r = design_stats(Dr)
        null_cvs.append(cv_r)
        null_nns.append(nn_r)
    null_cvs, null_nns = np.array(null_cvs), np.array(null_nns)
    cv_pctile = float((null_cvs < real_cv).mean() * 100)
    nn_pctile = float((null_nns < real_nn).mean() * 100)

    log(f"Design check: per-axis gap coefficient-of-variation = {real_cv:.3f} "
        f"(i.i.d.-random reference: mean {null_cvs.mean():.3f}, "
        f"range [{null_cvs.min():.3f}, {null_cvs.max():.3f}] over {n_null} synthetic draws)")
    log(f"  -> real design sits at the {cv_pctile:.0f}th percentile of the i.i.d.-random "
        f"distribution (lower percentile = more stratified/LHS-like). THIS is the decisive metric.")
    log(f"Design check (secondary, weaker signal at p={tidy_diams_nm.shape[1]} dims): "
        f"mean nearest-neighbor distance (axis-normalized) = {real_nn:.4f} "
        f"(i.i.d.-random reference: mean {null_nns.mean():.4f}, "
        f"range [{null_nns.min():.4f}, {null_nns.max():.4f}])")
    log(f"  -> real design sits at the {nn_pctile:.0f}th percentile. Reported for context only.")
    if cv_pctile > 15:
        log("  VERDICT: existing design statistically resembles PLAIN I.I.D. RANDOM sampling.")
    else:
        log("  VERDICT: existing design already shows per-axis stratification structure.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=120)
    axes[0].hist(null_cvs, bins=20, alpha=0.6, label=f"i.i.d. random ({n_null} synthetic draws)")
    axes[0].axvline(real_cv, color="crimson", lw=2, label="actual training design")
    axes[0].set_xlabel("mean per-axis gap coefficient-of-variation")
    axes[0].set_ylabel("count"); axes[0].set_title("Lower = more stratified (LHS-like)")
    axes[0].legend()
    axes[1].hist(null_nns, bins=20, alpha=0.6, label=f"i.i.d. random ({n_null} synthetic draws)")
    axes[1].axvline(real_nn, color="crimson", lw=2, label="actual training design")
    axes[1].set_xlabel("mean nearest-neighbor distance (axis-normalized)")
    axes[1].set_ylabel("count"); axes[1].set_title("Higher = more evenly spread")
    axes[1].legend()
    fig.suptitle(f"Figure 6 — is the existing {n_diam}-sample design already space-filling (LHS-like)?")
    savefig(fig, "fig6_design_quality.png")
    plt.show()


# 4. Train/validation split (same seed & logic as v1), matrices
rng = np.random.default_rng(rng_seed)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * train_fraction))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])
log(f"Split: {len(train_idx)} train / {len(val_idx)} val")


def flatten_pair(f_up, f_dn):
    return np.hstack([f_up.reshape(f_up.shape[0], -1), f_dn.reshape(f_dn.shape[0], -1)])


residual_matrix = flatten_pair(residual_fields_up, residual_fields_down)
lpa_matrix = flatten_pair(reference_fields_up, reference_fields_down)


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


# 6. NULL TEST — linear regression, u-features -> LPA-field PCA coefficients
# Must return ~0 error (PCA-truncation floor). Gates everything downstream.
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


up_size = nx_up * ny_up  # boundary between up- and down-monitor blocks in every flattened row


def per_monitor_error(recon, truth, mean):
    """Same metric as field_level_error, computed separately on the up- and
    down-monitor halves of each flattened row. Direct diagnostic for whether
    a feature set can represent BOTH monitors (up depends on t, down on r)."""
    e_up = field_level_error(recon[:, :up_size], truth[:, :up_size], mean[:, :up_size])
    e_dn = field_level_error(recon[:, up_size:], truth[:, up_size:], mean[:, up_size:])
    return e_up, e_dn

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
C_lpa_val = pca_project(lpa_matrix[val_idx], lpa_mean, lpa_comps)

# Precompute the u-features for train and validation sets, then standardise them.
U_train_raw = u_features(tidy_diams_nm[train_idx])
U_val_raw = u_features(tidy_diams_nm[val_idx])
u_mean = U_train_raw.mean(axis=0, keepdims=True)
u_std = U_train_raw.std(axis=0, keepdims=True)
u_std[u_std == 0] = 1.0
U_train = (U_train_raw - u_mean) / u_std
U_val = (U_val_raw - u_mean) / u_std

# Linear regression: fit the null model on the training set, then predict the LPA field on the validation set.
W_null = linear_fit(U_train, C_lpa_train)
lpa_recon_val = pca_reconstruct(linear_predict(W_null, U_val), lpa_mean, lpa_comps)
null_err = field_level_error(lpa_recon_val, lpa_matrix[val_idx], lpa_mean)
null_up, null_dn = per_monitor_error(lpa_recon_val, lpa_matrix[val_idx], lpa_mean)

# PCA-truncation floor: reconstruct val LPA fields from TRUE coefficients, on
# THIS basis (lpa_ncomp components, sized to hit 99.5% of COMBINED variance).
# Split by monitor: if this combined basis allocates most of its modes to
# whichever monitor has larger absolute field magnitude, the OTHER monitor's
# per-monitor floor will already be poor even with perfect coefficients —
# a basis-capacity limit, distinct from any feature or regression error.
lpa_ceiling = field_level_error(pca_reconstruct(C_lpa_val, lpa_mean, lpa_comps), lpa_matrix[val_idx], lpa_mean)
lpa_ceil_up, lpa_ceil_dn = per_monitor_error(
    pca_reconstruct(C_lpa_val, lpa_mean, lpa_comps), lpa_matrix[val_idx], lpa_mean)
log(f"LPA PCA components ({variance_threshold*100:.1f}% of COMBINED up+down variance): {lpa_ncomp}")
log(f"u-feature dim: {U_train.shape[1]} (Re/Im t x9, Re/Im r x9)")
log(f"Null-test val error (linear, u -> LPA field): {100*null_err.mean():.3f}%  [combined]")
log(f"  up monitor (depends on t):   {100*null_up.mean():.3f}%  (basis floor: {100*lpa_ceil_up.mean():.3f}%)")
log(f"  down monitor (depends on r): {100*null_dn.mean():.3f}%  (basis floor: {100*lpa_ceil_dn.mean():.3f}%)")
log(f"PCA truncation floor (true coeffs, combined): {100*lpa_ceiling.mean():.3f}%")

# Gate per-monitor against that monitor's OWN basis floor, not the blended
# combined number (which can be dominated by whichever monitor has larger
# absolute magnitude and hide a real per-monitor problem, or conversely flag
# a monitor whose floor is simply poor because this small combined basis
# doesn't allocate it enough modes).
UP_OK = null_up.mean() < max(2.0 * lpa_ceil_up.mean(), 0.02)
DOWN_OK = null_dn.mean() < max(2.0 * lpa_ceil_dn.mean(), 0.05)
NULL_OK = UP_OK and DOWN_OK
if NULL_OK:
    log("NULL TEST PASSED (per-monitor): pipeline is consistent; LPA is linear in u-features as expected.")
else:
    if not UP_OK:
        log("NULL TEST FAILED on UP monitor: this is unexpected (t-features should nearly hit its floor).")
        log("  Investigate: solver adapter units, diameter<->structure ordering, alpha scaling.")
    if not DOWN_OK:
        gap = null_dn.mean() - lpa_ceil_dn.mean()
        if gap < 0.15:
            log("NOTE: down monitor null error exceeds its OWN basis floor by only "
                f"{100*gap:.1f} pts — largely a basis-capacity limit, not a feature/regression bug.")
        else:
            log("NULL TEST FAILED on DOWN monitor, well beyond its own basis floor "
                f"({100*null_dn.mean():.1f}% vs floor {100*lpa_ceil_dn.mean():.1f}%): "
                "investigate r(d) construction independently of the basis-capacity effect.")


# 7. Augmentation consistency check (uses the null-test model, UP-MONITOR ONLY)
# For each op: permute a sample's diameters, predict its LPA field via the
# null-test model, and compare to the spatially-flipped original LPA field.
# Agreement validates (diameter permutation) x (field flip) jointly.
#
# Scored on the UP-MONITOR SLICE ONLY, deliberately: the null model is
# essentially exact there (~0.1% error above), so any error in this check is
# attributable to the symmetry mapping itself, not diluted or inflated by the
# down monitor's separate basis-capacity limitation (see NULL TEST section).
# Also runs independent of NULL_OK: a failed null test (feature/pipeline
# issue) is orthogonal to whether the symmetry permutation is defined
# correctly, and gating one behind the other previously let augmentation run
# fully unverified whenever the null test failed.
if USE_AUGMENTATION:
    log("\n=== AUGMENTATION CONSISTENCY CHECK (up-monitor slice only) ===")
    check_ids = train_idx[:8]
    worst = 0.0
    for op in AUG_OPS[1:]:
        p = diam_perm(op)
        d_t = tidy_diams_nm[check_ids][:, p]
        U_t = (u_features(d_t) - u_mean) / u_std
        pred = pca_reconstruct(linear_predict(W_null, U_t), lpa_mean, lpa_comps)
        f_up = np.stack([field_op(reference_fields_up[i], op) for i in check_ids])
        pred_up = pred[:, :up_size]
        truth_up = f_up.reshape(len(check_ids), -1)
        mean_up = lpa_mean[:, :up_size]
        err = np.linalg.norm(pred_up - truth_up, axis=1) / np.linalg.norm(truth_up - mean_up, axis=1)
        log(f"  op '{op}': mean rel error = {100*err.mean():.2f}%")
        worst = max(worst, err.mean())
    if worst > AUG_VERIFY_TOL:
        log(f"Augmentation check FAILED (worst {100*worst:.1f}% > {100*AUG_VERIFY_TOL:.0f}%).")
        log("  Likely the pillar-index <-> grid-position assumption is wrong.")
        log(f"  Try PILLAR_ORDER_TRANSPOSED = {not PILLAR_ORDER_TRANSPOSED} and rerun. Augmentation DISABLED.")
        USE_AUGMENTATION = False
    else:
        log("Augmentation check passed (up-monitor slice).")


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
    aug_d, aug_up, aug_dn, aug_group = [], [], [], []
    for op in AUG_OPS:
        p = diam_perm(op)
        aug_d.append(tidy_diams_nm[train_idx][:, p])
        aug_up.append(np.stack([field_op(residual_fields_up[i], op) for i in train_idx]))
        aug_dn.append(np.stack([field_op(residual_fields_down[i], op) for i in train_idx]))
        aug_group.append(train_idx)   # same original sample id, once per op
    d_train_nm = np.vstack(aug_d)
    residual_train_matrix = flatten_pair(np.vstack(aug_up), np.vstack(aug_dn))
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
C_val = C_res_val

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


def quad_expand(X):
    """Degree-2 polynomial features: [x, x_i*x_j (i<=j)]. Bias added by ridge."""
    n, m = X.shape
    cols = [X]
    for i in range(m):
        cols.append(X[:, i:] * X[:, i:i + 1])
    return np.hstack(cols)


Xq_train = quad_expand(Xu_train)
Xq_val = quad_expand(Xu_val)
log(f"Feature dims: d-space {Xd_train.shape[1]}, u-space {Xu_train.shape[1]}, u-quadratic {Xq_train.shape[1]}")


# 9. Per-mode regressions (all CV loops now GROUPED — see section 5b)
def ridge_fit_predict(Xtr, Ctr, Xva, lambdas, groups=None, k=5, seed=0, label="ridge"):
    """Per-mode ridge with per-mode lambda chosen by k-fold CV. Complex targets.
    `groups`: array of length Xtr.shape[0] giving each row's original-sample
    group id (see grouped_folds). If None, defaults to one group per row
    (i.e. ungrouped/no-augmentation behavior)."""
    n, m = Xtr.shape
    A = np.hstack([Xtr, np.ones((n, 1))])
    Av = np.hstack([Xva, np.ones((Xva.shape[0], 1))])
    if groups is None:
        groups = np.arange(n)
    folds = grouped_folds(groups, k=k, seed=seed)
    n_modes = Ctr.shape[1]
    pred = np.empty((Xva.shape[0], n_modes), dtype=complex)
    chosen = np.empty(n_modes)
    t_start = time.time()
    for j in range(n_modes):
        cv_err = []
        for lam in lambdas:
            errs = []
            for i in range(k):
                te = folds[i]
                tr = np.concatenate([folds[q] for q in range(k) if q != i])
                G = A[tr].T @ A[tr] + lam * np.eye(m + 1)
                w = np.linalg.solve(G, A[tr].T @ Ctr[tr, j])
                e = A[te] @ w - Ctr[te, j]
                errs.append(np.linalg.norm(e) / max(np.linalg.norm(Ctr[te, j]), 1e-30))
            cv_err.append(np.mean(errs))
        lam = lambdas[int(np.argmin(cv_err))]
        chosen[j] = lam
        G = A.T @ A + lam * np.eye(m + 1)
        w = np.linalg.solve(G, A.T @ Ctr[:, j])
        pred[:, j] = Av @ w
        if (j + 1) % 5 == 0 or j == n_modes - 1:
            el = time.time() - t_start
            stage(f"    {label}: mode {j+1}/{n_modes} ({el:.1f}s elapsed, "
                  f"ETA {el/(j+1)*(n_modes-j-1):.1f}s)")
    return pred, chosen


def rbf_kernel(X, Z, ell):
    X2 = np.sum((X / ell) ** 2, 1)
    Z2 = np.sum((Z / ell) ** 2, 1)
    r2 = X2[:, None] - 2 * (X / ell) @ (Z / ell).T + Z2[None, :]
    return np.exp(-0.5 * r2)


def rbf_fit_predict(Xtr, Ctr, Xva, ells, lambdas, groups=None, k=5, seed=0, max_centers=800, label="rbf"):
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
ELLS = 10.0 ** np.linspace(-0.7, 1.3, 7)

log("\n=== FITTING SURROGATES (per-mode, grouped CV) ===")
models = {}
stage("  linear (d-space)...")
models["Linear (d)"], _ = ridge_fit_predict(Xd_train, C_train, Xd_val, lambdas=[1e-9], groups=train_groups, label="lin-d")
stage("  RBF (d-space)...")
models["RBF (d)"], rbf_d_hp = rbf_fit_predict(Xd_train, C_train, Xd_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-d")
stage("  linear (u-space)...")
models["Linear (u)"], _ = ridge_fit_predict(Xu_train, C_train, Xu_val, lambdas=[1e-9], groups=train_groups, label="lin-u")
stage("  quadratic ridge (u-space)...")
models["Quad ridge (u)"], quad_lams = ridge_fit_predict(Xq_train, C_train, Xq_val, LAMBDAS, groups=train_groups, label="quad-u")
stage("  RBF (u-space)...")
models["RBF (u)"], rbf_u_hp = rbf_fit_predict(Xu_train, C_train, Xu_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-u")

# Baselines
models["Predict mean"] = np.zeros_like(C_val)  # zero coefficients == train mean


# 10. Results: summary table, per-mode plot, field maps
log("\n=== VALIDATION RESULTS (field-level error, v1 metric) ===")
log(f"{'Model':>16} | {'mean err %':>10} | {'median %':>9} | {'up %':>7} | {'down %':>7}")
log("-" * 63)
results = {}
for name, C_pred in models.items():
    recon = pca_reconstruct(C_pred, res_mean, res_comps)
    err = field_level_error(recon, residual_matrix[val_idx], res_mean)
    e_up, e_dn = per_monitor_error(recon, residual_matrix[val_idx], res_mean)
    results[name] = err
    log(f"{name:>16} | {100*err.mean():>9.2f}% | {100*np.median(err):>8.2f}% | "
        f"{100*e_up.mean():>6.1f}% | {100*e_dn.mean():>6.1f}%")
log("-" * 63)
ceil_up, ceil_dn = per_monitor_error(
    pca_reconstruct(C_res_val, res_mean, res_comps), residual_matrix[val_idx], res_mean)
log(f"{'Ceiling (true C)':>16} | {100*ceiling.mean():>9.2f}% | {100*np.median(ceiling):>8.2f}% | "
    f"{100*ceil_up.mean():>6.1f}% | {100*ceil_dn.mean():>6.1f}%")
log("(100% == predicting the training mean; v1 scored Linear 89.4 / RBF 86.7 / MLP 98.3 on this metric)")
log("(up/down columns isolate whether a feature set can represent EACH monitor's physics)")
log("(CV used to select hyperparameters above is GROUPED by original sample -- see section 5b -- "
    "so these numbers should not benefit from the augmentation-leakage effect that would otherwise inflate performance.)")

# Bar chart
order = ["Predict mean", "Linear (d)", "RBF (d)", "Linear (u)", "Quad ridge (u)", "RBF (u)"]
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
vals = [100 * results[k].mean() for k in order]
colors = ["#999999", "#c44e52", "#c44e52", "#4c72b0", "#4c72b0", "#4c72b0"]
ax.bar(order, vals, color=colors)
ax.axhline(100 * ceiling.mean(), color="k", ls="--", lw=1, label=f"ceiling (true coeffs): {100*ceiling.mean():.1f}%")
ax.axhline(100, color="gray", ls=":", lw=1)
ax.set_ylabel("mean validation field error (%)")
ax.set_title("Figure 2 — d-space vs u-space surrogates (red = v1 parameterization, blue = u-features)")
ax.legend()
plt.xticks(rotation=20)
savefig(fig, "fig2_model_comparison.png")
plt.show()


# Per-mode learnability plot
def per_mode_error(C_pred):
    num = np.abs(C_pred - C_val) ** 2
    den = np.mean(np.abs(C_val) ** 2, axis=0, keepdims=True)
    return np.sqrt(np.mean(num, axis=0) / den.ravel())


fig, ax1 = plt.subplots(figsize=(10, 4.5), dpi=120)
mode_idx = np.arange(1, res_ncomp + 1)
for name, style in [("Linear (u)", "o-"), ("RBF (u)", "s-"), ("RBF (d)", "^--")]:
    ax1.plot(mode_idx, 100 * per_mode_error(models[name]), style, label=name, ms=4)
ax1.axhline(100, color="gray", ls=":", lw=1)
ax1.set_xlabel("residual PCA mode index")
ax1.set_ylabel("per-mode relative error (%)")
ax1.set_title("Figure 3 — which modes are learnable (100% = no better than mean)")
mode_var = np.mean(np.abs(C_val) ** 2, axis=0)
ax2 = ax1.twinx()
ax2.semilogy(mode_idx, mode_var / mode_var.sum(), color="gray", alpha=0.5, lw=1)
ax2.set_ylabel("mode variance share (val, log)", color="gray")
ax1.legend(loc="upper left")
savefig(fig, "fig3_per_mode_learnability.png")
plt.show()

# Field maps: best u-space model, median validation sample
best_name = min(["Linear (u)", "Quad ridge (u)", "RBF (u)"], key=lambda k: results[k].mean())
err_best = results[best_name]
show_i = int(np.argsort(err_best)[len(err_best) // 2])  # median-error sample
recon_best = pca_reconstruct(models[best_name], res_mean, res_comps)
up_size = nx_up * ny_up
truth_map = residual_matrix[val_idx][show_i, :up_size].reshape(nx_up, ny_up)
pred_map = recon_best[show_i, :up_size].reshape(nx_up, ny_up)
fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120)
for row, (fn, lab) in enumerate([(np.abs, "|residual|"), (np.angle, "arg(residual)")]):
    cm = "viridis" if row == 0 else "twilight_shifted"
    for col, (arr, t) in enumerate([(truth_map, "FDTD truth"), (pred_map, f"{best_name} prediction"),
                                    (truth_map - pred_map, "error")]):
        im = axes[row, col].imshow(fn(arr).T, origin="lower", cmap=cm)
        axes[row, col].set_title(f"{lab} — {t}")
        fig.colorbar(im, ax=axes[row, col])
fig.suptitle(f"Figure 4 — median validation sample, up monitor ({best_name}, err {100*err_best[show_i]:.1f}%)")
savefig(fig, "fig4_field_maps.png")
plt.show()


# 11. ARD lengthscale diagnostic (joint, coarse) — evidence, not a model
if RUN_ARD_DIAGNOSTIC:
    log("\n=== ARD LENGTHSCALE DIAGNOSTIC ===")

    def ard_diag(X, C, groups, label, n_restarts=4, seed=1):
        n, m = X.shape
        folds = grouped_folds(groups, k=5, seed=0)

        def cv(logp):
            ell = np.exp(logp[:m]); lam = np.exp(logp[-1])
            errs = []
            for i in range(5):
                te = folds[i]
                tr = np.concatenate([folds[q] for q in range(5) if q != i])
                Phi = rbf_kernel(X[tr], X[tr], ell)
                G = Phi.T @ Phi + lam * np.eye(len(tr))
                W = np.linalg.solve(G, Phi.T @ C[tr])
                P = rbf_kernel(X[te], X[tr], ell) @ W
                errs.append(np.linalg.norm(P - C[te]) / np.linalg.norm(C[te]))
            return np.mean(errs)

        rr = np.random.default_rng(seed)
        best = None
        stage(f"  ARD [{label}]: {n_restarts} restarts, {m+1} hyperparams, "
              f"L-BFGS with finite-difference gradients ({(m+2)} CV evals/step)...")
        for a in range(n_restarts):
            t_r = time.time()
            x0 = np.full(m + 1, np.log(2.0)) if a == 0 else rr.normal(np.log(2.0), 0.7, m + 1)
            res = minimize(cv, x0, method="L-BFGS-B")
            stage(f"  ARD [{label}]: restart {a+1}/{n_restarts} done "
                  f"(cv {res.fun:.3f}, {res.nfev} evals, {time.time()-t_r:.1f}s)")
            if best is None or res.fun < best.fun:
                best = res
        ell = np.exp(best.x[:m])
        log(f"  {label}: CV err {best.fun:.3f}, lengthscales (standardized units):")
        log(f"    {np.array2string(np.round(ell, 2), max_line_width=120)}")
        log(f"    interpretation: >>1 per-dim = input ignored; <<1 = sub-sample-spacing wiggle (unresolvable)")
        return ell

    # Subsample by GROUP (not row), so every group's augmented copies that
    # survive the subsample stay together — otherwise the subsample itself
    # could reintroduce the leak by splitting a group across in/out.
    unique_groups = np.unique(train_groups)
    n_group_sub = min(75, len(unique_groups))  # ~75 groups x up to 4 copies ~= 300 rows
    sub_groups = np.random.default_rng(2).choice(unique_groups, n_group_sub, replace=False)
    sub = np.where(np.isin(train_groups, sub_groups))[0]

    ard_d = ard_diag(Xd_train[sub], C_train[sub], train_groups[sub], "d-space (9 dims)")
    ard_u = ard_diag(Xu_train[sub], C_train[sub], train_groups[sub], f"u-space ({Xu_train.shape[1]} dims)")

    fig, ax = plt.subplots(figsize=(9, 4), dpi=120)
    ax.semilogy(np.arange(1, len(ard_d) + 1), ard_d, "o-", label=f"d-space ({len(ard_d)} dims, per pillar)")
    ax.semilogy(np.arange(1, len(ard_u) + 1), ard_u, "s-",
                label=f"u-space ({len(ard_u)} dims: Re/Im t, Re/Im r)")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("input dimension"); ax.set_ylabel("ARD lengthscale (standardized)")
    ax.set_title("Figure 5 — ARD lengthscales: ~1 = resolvable smooth dependence")
    ax.legend()
    savefig(fig, "fig5_ard_lengthscales.png")
    plt.show()


# 12. Learning curve: does error keep falling with MORE (independent) training
#     samples, or has it already plateaued? Directly tests whether generating
#     more Tidy3D samples (cheap, ~$0.025/run) would help, versus the
#     alternative that a global regression over 9-/36-dim inputs is
#     structurally the wrong tool regardless of sample count (favoring the
#     defect-extraction / local-neighborhood approach instead). Refits the
#     FULL pipeline (PCA basis + u-features + RBF) at each subset size, since
#     that mirrors what "collect n_sub samples total" would actually look
#     like in practice.
if RUN_LEARNING_CURVE:
    stage("\n=== LEARNING CURVE (does more data help?) ===")

    def learning_curve_point(n_sub, seed):
        rng_lc = np.random.default_rng(seed)
        sub_idx = rng_lc.choice(train_idx, size=n_sub, replace=False)

        aug_d, aug_up, aug_dn, aug_group = [], [], [], []
        for op in AUG_OPS:
            p = diam_perm(op)
            aug_d.append(tidy_diams_nm[sub_idx][:, p])
            aug_up.append(np.stack([field_op(residual_fields_up[i], op) for i in sub_idx]))
            aug_dn.append(np.stack([field_op(residual_fields_down[i], op) for i in sub_idx]))
            aug_group.append(sub_idx)
        d_sub_train = np.vstack(aug_d)
        res_sub_train = flatten_pair(np.vstack(aug_up), np.vstack(aug_dn))
        sub_groups = np.concatenate(aug_group)

        # Fresh PCA basis from just this subset (mimics genuinely having only
        # n_sub samples on hand, basis included).
        mean_s, comps_s, ncomp_s = pca_fit(res_sub_train, variance_threshold)
        C_sub_train = pca_project(res_sub_train, mean_s, comps_s)

        Uu_sub_raw = u_features(d_sub_train)
        Uu_val_raw_lc = u_features(tidy_diams_nm[val_idx])
        mu_s, sd_s = Uu_sub_raw.mean(0, keepdims=True), Uu_sub_raw.std(0, keepdims=True)
        sd_s[sd_s == 0] = 1.0
        Xu_sub_train = (Uu_sub_raw - mu_s) / sd_s
        Xu_sub_val = (Uu_val_raw_lc - mu_s) / sd_s

        pred_s, _ = rbf_fit_predict(Xu_sub_train, C_sub_train, Xu_sub_val,
                                     ELLS, LAMBDAS, groups=sub_groups, label=f"lc-n{n_sub}-s{seed}")
        recon_s = pca_reconstruct(pred_s, mean_s, comps_s)
        e_up_s, e_dn_s = per_monitor_error(recon_s, residual_matrix[val_idx], mean_s)
        return e_up_s.mean(), e_dn_s.mean(), ncomp_s

    n_grid = sorted(set(min(len(train_idx), round(len(train_idx) * f))
                         for f in (0.2, 0.3, 0.4, 0.6, 0.8, 1.0)))
    n_repeats = {n: (1 if n == len(train_idx) else 2) for n in n_grid}
    lc_up, lc_dn, lc_ncomp = [], [], []
    for n_sub in n_grid:
        ups, dns, ncomps = [], [], []
        for rep in range(n_repeats[n_sub]):
            eu, ed, nc = learning_curve_point(n_sub, seed=100 + rep)
            ups.append(eu); dns.append(ed); ncomps.append(nc)
        lc_up.append(float(np.mean(ups))); lc_dn.append(float(np.mean(dns)))
        lc_ncomp.append(float(np.mean(ncomps)))
        stage(f"  n_sub={n_sub} ({n_repeats[n_sub]} repeat(s)): "
              f"up err {100*np.mean(ups):.1f}%  down err {100*np.mean(dns):.1f}%  "
              f"(residual PCA used {np.mean(ncomps):.1f} components)")

    log("\nLearning curve (up-monitor / down-monitor RBF(u) error vs base training-set size, grouped CV):")
    for n_sub, eu, ed, nc in zip(n_grid, lc_up, lc_dn, lc_ncomp):
        log(f"  n_sub={n_sub:>4} (x4 aug = {4*n_sub:>4}): up {100*eu:5.1f}%   "
            f"down {100*ed:5.1f}%   (basis: {nc:.0f} comps)")

    if lc_up[-1] > 0 and lc_up[-2] > 0:
        slope = (np.log(lc_up[-1]) - np.log(lc_up[-2])) / (np.log(n_grid[-1]) - np.log(n_grid[-2]))
        log(f"Local log-log slope near n={n_grid[-1]}: {slope:.2f} "
            f"(near 0 = plateaued; more negative = still improving with data)")
        if slope < -0.15:
            log("  -> still falling meaningfully at the largest available n: "
                "more base samples plausibly would help further.")
        else:
            log("  -> close to flat at the largest available n: more samples of the SAME kind "
                "may show diminishing returns; the remaining gap looks more like a "
                "representation/architecture limit than a raw sample-count limit.")

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    ax.plot(n_grid, [100 * e for e in lc_up], "o-", label="up monitor (RBF-u)")
    ax.plot(n_grid, [100 * e for e in lc_dn], "s-", label="down monitor (RBF-u)")
    ax.axhline(100 * ceil_up.mean(), color="C0", ls="--", lw=1, alpha=0.6, label="up ceiling (full data)")
    ax.axhline(100 * ceiling.mean(), color="gray", ls=":", lw=1, label="combined ceiling (full data)")
    ax.set_xscale("log")
    ax.set_xlabel("base (unaugmented) training samples")
    ax.set_ylabel("validation field error (%)")
    ax.set_title("Figure 7 — learning curve: does error keep falling with more data? (grouped CV)")
    ax.legend()
    savefig(fig, "fig7_learning_curve.png")
    plt.show()


# 13. Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")