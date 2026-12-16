import os
import glob
import time
import zipfile
import numpy as np
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator, interp1d
import jax

jax.config.update("jax_enable_x64", True)  # must be set before any JAX tracing
from LPA_Gaussian import build_isolated_pillar_solver  # single-pillar solver (JAX, vmapped)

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

OUT_DIR = f"{N_SAMPLES}_Outputs_Compare_v7_RBF"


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
PITCH_NM = 225.0  # must match LPA's `pitch`
LATTICE_PERIOD_UM = 3 * PITCH_NM / 1000.0  # n_array=3 pillars/side, in Tidy3D's um units


def _pos(k):
    r, c = k // 3, k % 3
    return (c, r) if PILLAR_ORDER_TRANSPOSED else (r, c)


def _idx(r, c):
    for k in range(9):
        if _pos(k) == (r, c):
            return k
    raise KeyError

def _parse_op(op):
    """op format: '<point_op>_t<sr><sc>', e.g. 'mx_t12' -> ('mx', 1, 2).
    (sr, sc) are translations in pillar-pitches (0-2), wrapping mod 3."""
    point_op, t = op.split("_t")
    return point_op, int(t[0]), int(t[1])


def diam_perm(op):
    """Returns index array p such that new_diams[k] = old_diams[p[k]]."""
    point_op, sr, sc = _parse_op(op)
    p = np.empty(9, dtype=int)
    for k in range(9):
        r, c = _pos(k)
        # Translate first, then apply the point-op to the translated position.
        # Translate in the opposite direction to find the original pillar that maps to (r, c) after translation.
        # (rs, cs) is the original pillar's position that maps to (r, c) after the op.
        rt, ct = (r - sr) % 3, (c - sc) % 3
        if point_op == "e":
            rs, cs = rt, ct
        elif point_op == "mx":      # x -> -x  (col -> 2-col)
            rs, cs = rt, 2 - ct
        elif point_op == "my":      # y -> -y  (row -> 2-row)
            rs, cs = 2 - rt, ct
        elif point_op == "c2":
            rs, cs = 2 - rt, 2 - ct
        else:
            raise KeyError(op)
        # Find the index of the translated position in the original grid.
        p[k] = _idx(rs, cs)
    return p


def periodic_shift(field2d, x, y, shift_x, shift_y):
    """Shifts a complex field sampled on grid (x, y) by (shift_x, shift_y),
    wrapping periodically. Uses RegularGridInterpolator (not an FFT phase
    ramp) because Tidy3D's GridSpec.auto mesh is non-uniform -- an FFT-based
    shift silently assumes uniform sampling.
    Wraps using the TRUE physical lattice period (LATTICE_PERIOD_UM), not
    x[-1]-x[0]: the latter is measured from the cropped grid, which falls
    short of the true period by up to a couple of Tidy3D mesh cells
    (crop_to_bounds trims to the nearest grid point inside the LPA window,
    not the exact boundary) -- wrapping on that shorter span silently
    mis-located every wrapped sample by the shortfall."""
    # (x, y) are the source grid coordinates; field2d is sampled on that grid.
    # interp_re and interp_im are the interpolators for the real and imaginary parts of the field.
    interp_re = RegularGridInterpolator((x, y), field2d.real, bounds_error=False, fill_value=0.0)
    interp_im = RegularGridInterpolator((x, y), field2d.imag, bounds_error=False, fill_value=0.0)
    # Xd and Yd are the destination grid coordinates --> Xd[i, j] = x[i], Yd[i, j] = y[j] for all i, j.
    # So (Xd[i, j], Yd[i, j]) is the destination coordinate corresponding to field2d[i, j].
    Xd, Yd = np.meshgrid(x, y, indexing="ij")
    # xs and ys are the source coordinates that map to the destination grid after applying the shift and wrapping.
    # We substract the minimum x[0] and y[0] to center the coordinates around zero before applying the modulo operation for wrapping.
    # After wrapping, we add back the minimum x[0] and y[0] to shift the coordinates back to the original range.
    xs = np.clip((Xd - shift_x - x[0]) % LATTICE_PERIOD_UM + x[0], x[0], x[-1])
    ys = np.clip((Yd - shift_y - y[0]) % LATTICE_PERIOD_UM + y[0], y[0], y[-1])
    pts = np.stack([xs.ravel(), ys.ravel()], axis=-1)
    return (interp_re(pts) + 1j * interp_im(pts)).reshape(field2d.shape)


def field_op(field2d, op, x, y):
    """Apply the coordinate flip + periodic translation to an (nx, ny) array;
    x=axis0, y=axis1. (x, y) must be that field's OWN coordinate grid (up-
    and down-monitor grids differ), in the same units as PITCH_NM/1000."""
    point_op, sr, sc = _parse_op(op)
    if point_op == "e":
        out = field2d
    elif point_op == "mx":
        out = field2d[::-1, :]
    elif point_op == "my":
        out = field2d[:, ::-1]
    elif point_op == "c2":
        out = field2d[::-1, ::-1]
    else:
        raise KeyError(op)
    if sr or sc:
        out = periodic_shift(out, x, y, shift_x=sc * PITCH_NM / 1000.0, shift_y=sr * PITCH_NM / 1000.0)
    return out


POINT_OPS = ["e", "mx", "my", "c2"]
TRANSLATIONS = [(sr, sc) for sr in range(3) for sc in range(3)]  # (0,0) first = identity

# Full point-group x translation composition -- the exact symmetry group of
# an infinite periodic tiling of this 3x3 cell. AUG_OPS[0] must stay the true
# identity ("e_t00"): the consistency checks below assume it via AUG_OPS[1:].
AUG_OPS = [f"{p}_t{sr}{sc}" for p in POINT_OPS for (sr, sc) in TRANSLATIONS]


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


def neighbor_pairs_wrapped():
    """Edge-adjacent (r, c) index pairs on the 3x3 grid, using TOROIDAL
    adjacency: col 2 <-> col 0 and row 2 <-> row 0 also count as adjacent,
    since Tidy3D/LPA impose periodic boundaries in x and y-- the simulated structure
    is an infinite tiling of this 3x3 cell, so every pillar has exactly 4 nearest
    neighbors at pitch_nm, not just the 2-3 an open (non-periodic) grid
    would give edge/corner pillars. 18 pairs total (the 12 from
    neighbor_pairs() plus 6 wrap-around edges). Same diagonal-neighbor
    exclusion and edge-to-edge gap assumption as neighbor_pairs() -- a
    wrapped diagonal pair is still pitch_nm*sqrt(2) apart, not pitch_nm."""
    pairs = []
    for k1 in range(9):
        for k2 in range(k1 + 1, 9):
            r1, c1 = _pos(k1)
            r2, c2 = _pos(k2)
            dr = min(abs(r1 - r2), 3 - abs(r1 - r2))
            dc = min(abs(c1 - c2), 3 - abs(c1 - c2))
            if dr + dc == 1:
                pairs.append((k1, k2))
    return pairs


NEIGHBOR_PAIRS_WRAPPED = neighbor_pairs_wrapped()


def coupling_features(d, pitch_nm=PITCH_NM, pairs=NEIGHBOR_PAIRS):
    """(n, 9) diameters -> (n, 2*len(pairs)) real features: estimated
    edge-to-edge gap and a diameter cross term, per edge-adjacent pair."""
    feats = []
    for k1, k2 in pairs:
        feats.append(pitch_nm - (d[:, k1] + d[:, k2]) / 2.0)
        feats.append(d[:, k1] * d[:, k2])
    return np.stack(feats, axis=1)


def severity_features(d, pairs=NEIGHBOR_PAIRS_WRAPPED):
    """(n, 9) diameters -> (n, 2*len(pairs)) alignment scores, one t-based
    and one r-based per edge-adjacent pair. Both t and r come out of the
    same per-pillar gaussian_rolloff_filter blend (see gaussian_rolloff_filter
    in LPA.py), so the same near-origin hypersensitivity applies to
    either: alignment(A, B) = |A+B| / (|A|+|B|), bounded in [0, 1], is 1
    when a pair's values are well aligned in the complex plane (no risk)
    and 0 when they are exactly antipodal and equal-magnitude -- the case
    where the straight-line complex blend passes through the origin and
    produces a near-zero-amplitude dip with a hypersensitive phase right
    at that seam. r was initially assumed to carry no signal for this
    file's target (the up-monitor field, driven nominally by t alone), but
    the full u-basis (t+r) measurably outperforms the t-only basis here,
    so r's near-null structure is included too rather than assumed away.
    u_features() already contains the raw ingredients (Re/Im t, r per
    pillar) needed to derive this, but only as a multiplicative
    combination across pairs of columns -- computing it explicitly gives
    the regressor a direct handle on "is there a near-null risk here, and
    how severe" instead of forcing it to rediscover that nonlinear
    combination on its own."""
    def alignment(c):
        feats = []
        for k1, k2 in pairs:
            A, B = c[:, k1], c[:, k2]
            feats.append(np.abs(A + B) / (np.abs(A) + np.abs(B)))
        return np.stack(feats, axis=1)
    return np.hstack([alignment(t_of_d(d)), alignment(r_of_d(d))])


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
        truth = np.stack([field_op(reference_fields_up[i], op, x_coords_up, y_coords_up) for i in check_ids]).reshape(len(check_ids), -1)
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
        aug_up.append(np.stack([field_op(residual_fields_up[i], op, x_coords_up, y_coords_up) for i in train_idx]))
        aug_group.append(train_idx)   # same original sample id, once per op
    d_train_nm = np.vstack(aug_d)
    residual_train_matrix = flatten_field(np.vstack(aug_up))
    train_groups = np.concatenate(aug_group)
    del aug_d, aug_up, aug_group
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


# u+d+coupling-wrapped: same as u+d+coupling, but coupling_features() is
# built from neighbor_pairs_wrapped() (18 pairs, includes the 6 periodic
# wrap-around edges) instead of neighbor_pairs() (12 pairs, open grid only).
# Kept as its own separate feature set/model (not a replacement for
# u+d+coupling) specifically so the two can be compared head-to-head to see
# how much the wrap-around pairs actually help.
Cpw_train_raw = coupling_features(d_train_nm, pairs=NEIGHBOR_PAIRS_WRAPPED)
Cpw_val_raw = coupling_features(d_val_nm, pairs=NEIGHBOR_PAIRS_WRAPPED)
Uudcw_train_raw = np.hstack([Uud_train_raw, Cpw_train_raw])
Uudcw_val_raw = np.hstack([Uud_val_raw, Cpw_val_raw])
uudcw_mu = Uudcw_train_raw.mean(axis=0, keepdims=True)
uudcw_sd = Uudcw_train_raw.std(axis=0, keepdims=True)
uudcw_sd[uudcw_sd == 0] = 1.0
Xudcw_train = (Uudcw_train_raw - uudcw_mu) / uudcw_sd
Xudcw_val = (Uudcw_val_raw - uudcw_mu) / uudcw_sd


# u+d+coupling-wrapped+severity: u+d+coupling-wrapped plus the near-null
# alignment score (see severity_features) for every wrapped edge-adjacent
# pair. Tests whether telling the regressor explicitly where a severe
# gaussian_rolloff_filter near-null is likely to sit helps it predict the
# residual better than inferring that purely from raw u-features.
Sev_train_raw = severity_features(d_train_nm)
Sev_val_raw = severity_features(d_val_nm)
Uudcws_train_raw = np.hstack([Uudcw_train_raw, Sev_train_raw])
Uudcws_val_raw = np.hstack([Uudcw_val_raw, Sev_val_raw])
uudcws_mu = Uudcws_train_raw.mean(axis=0, keepdims=True)
uudcws_sd = Uudcws_train_raw.std(axis=0, keepdims=True)
uudcws_sd[uudcws_sd == 0] = 1.0
Xudcws_train = (Uudcws_train_raw - uudcws_mu) / uudcws_sd
Xudcws_val = (Uudcws_val_raw - uudcws_mu) / uudcws_sd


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
    f"u+d {Xud_train.shape[1]}, u+d+coupling {Xudc_train.shape[1]}, "
    f"u+d+coupling-wrapped {Xudcw_train.shape[1]}, "
    f"u+d+coupling-wrapped+severity {Xudcws_train.shape[1]}, t-only {Xt_train.shape[1]}")

# 9. Per-mode regressions (all CV loops now GROUPED — see section 5b)
def rbf_kernel(X, Z, ell):
    X2 = np.sum((X / ell) ** 2, 1)
    Z2 = np.sum((Z / ell) ** 2, 1)
    r2 = X2[:, None] - 2 * (X / ell) @ (Z / ell).T + Z2[None, :]
    return np.exp(-0.5 * r2)


RBF_ROW_CHUNK = 20000  # rows per kernel block in rbf_normal_eqs (bounds peak memory)


def rbf_normal_eqs(X, C, centers, ell, chunk=RBF_ROW_CHUNK):
    """(Phi^T Phi, Phi^T C) for Phi = rbf_kernel(X, centers, ell), summed
    over row blocks of X so the full (n_rows, n_centers) Phi never exists
    at once -- at 36x augmentation one training fold's Phi alone is
    ~2.3 GB. Phi is real and C complex, so Phi^T C is formed from C.real
    and C.imag separately instead of numpy up-casting each Phi block."""
    m = centers.shape[0]
    G = np.zeros((m, m))
    B = np.zeros((m, C.shape[1]), dtype=complex)
    for s in range(0, X.shape[0], chunk):
        Phi = rbf_kernel(X[s:s + chunk], centers, ell)
        Cs = C[s:s + chunk]
        G += Phi.T @ Phi
        B += Phi.T @ Cs.real + 1j * (Phi.T @ Cs.imag)
    return G, B


def rbf_fit_predict(Xtr, Ctr, Xva, ells, lambdas, groups=None, k=5, seed=0, max_centers=1500, label="rbf"):
    """Per-mode isotropic-RBF ridge; per-mode (ell, lambda) via k-fold CV.
    Centers = (subsampled) training points. `groups` as in ridge_fit_predict.

    During CV, each fold's kernel centers are subsampled from that fold's
    TRAINING rows only (never the held-out rows) -- otherwise a held-out
    point's own location could appear as a basis center, leaking test-point
    location information into the CV score independent of the grouped-fold
    label leakage fix in section 5b. The final (post-CV) fit still uses
    centers from the full training set, since there is no held-out data left
    to leak from at that point.

    Loops run fold -> ell -> lambda with all modes solved together: the
    Gram matrix Phi^T Phi depends only on (fold, ell), so it is built once
    per (fold, ell) rather than once per (mode, ell, lambda, fold), and no
    kernel matrix outlives its own (fold, ell) iteration. Precomputing and
    caching every fold's kernels up front (as this function used to) needs
    ~170 GB at 36x augmentation. Per-mode CV criterion, center draws (same
    RNG order) and the first-minimum tie-break over (ell, lambda) are
    unchanged."""
    n = Xtr.shape[0]
    if groups is None:
        groups = np.arange(n)
    rng_ = np.random.default_rng(seed)
    folds = grouped_folds(groups, k=k, seed=seed)
    n_modes = Ctr.shape[1]
    t_start = time.time()

    # fold_err[i, a, b, j] = fold i's held-out relative error for mode j under (ells[a], lambdas[b])
    fold_err = np.empty((k, len(ells), len(lambdas), n_modes))
    stage(f"    {label}: grouped CV = {len(ells)} ells x {len(lambdas)} lambdas x {k} folds, "
          f"{n_modes} modes scored independently (centers from train-fold rows only)...")
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[q] for q in range(k) if q != i])
        X_tr, C_tr, X_te, C_te = Xtr[tr], Ctr[tr], Xtr[te], Ctr[te]
        c_i = X_tr if len(tr) <= max_centers else X_tr[rng_.choice(len(tr), max_centers, replace=False)]
        eye = np.eye(c_i.shape[0])
        te_norm = np.maximum(np.linalg.norm(C_te, axis=0), 1e-30)
        for a, e in enumerate(ells):
            G, B = rbf_normal_eqs(X_tr, C_tr, c_i, e)
            Phi_te = rbf_kernel(X_te, c_i, e)
            for b, lam in enumerate(lambdas):
                W = np.linalg.solve(G + lam * eye, B)
                pred_te = Phi_te @ W.real + 1j * (Phi_te @ W.imag)
                fold_err[i, a, b] = np.linalg.norm(pred_te - C_te, axis=0) / te_norm
        el = time.time() - t_start
        stage(f"    {label}: CV fold {i + 1}/{k} done ({el:.1f}s elapsed, "
              f"ETA {el / (i + 1) * (k - i - 1) / 60:.1f} min)")
    cv_err = fold_err.mean(axis=0)  # (n_ells, n_lambdas, n_modes)

    # argmin takes the first minimum in (ell, lambda) row-major order -- the
    # same winner a nested `for e: for lam: if m < best` loop would keep.
    chosen = []
    for j in range(n_modes):
        a, b = np.unravel_index(np.argmin(cv_err[:, :, j]), cv_err.shape[:2])
        chosen.append((ells[a], lambdas[b]))
        stage(f"    {label}: mode {j + 1}/{n_modes}: cv_err {cv_err[a, b, j]:.3f}, "
              f"ell {ells[a]:.2f}, lam {lambdas[b]:.1e}")

    # Final fit on all training rows: one Gram matrix per distinct winning ell.
    centers = Xtr if n <= max_centers else Xtr[rng_.choice(n, max_centers, replace=False)]
    eye = np.eye(centers.shape[0])
    pred = np.empty((Xva.shape[0], n_modes), dtype=complex)
    for e in sorted({e_j for e_j, _ in chosen}):
        G, B = rbf_normal_eqs(Xtr, Ctr, centers, e)
        Phi_val = rbf_kernel(Xva, centers, e)
        for j, (e_j, lam) in enumerate(chosen):
            if e_j == e:
                pred[:, j] = Phi_val @ np.linalg.solve(G + lam * eye, B[:, j])
    stage(f"    {label}: final fit done ({time.time() - t_start:.1f}s total)")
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


#stage("  RBF (d-space)...")
#models["RBF (d)"], rbf_d_hp = rbf_fit_predict(Xd_train, C_train, Xd_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-d")
#summarize_hp("RBF (d)", rbf_d_hp)
#stage("  RBF (u-space)...")
#models["RBF (u)"], rbf_u_hp = rbf_fit_predict(Xu_train, C_train, Xu_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-u")
#summarize_hp("RBF (u)", rbf_u_hp)
#stage("  RBF (u+d hybrid)...")
#models["RBF (u+d)"], rbf_ud_hp = rbf_fit_predict(Xud_train, C_train, Xud_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-ud")
#summarize_hp("RBF (u+d)", rbf_ud_hp)
#stage("  RBF (u+d+coupling)...")
#models["RBF (u+d+coupling)"], rbf_udc_hp = rbf_fit_predict(Xudc_train, C_train, Xudc_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-udc")
#summarize_hp("RBF (u+d+coupling)", rbf_udc_hp)
#stage("  RBF (u+d+coupling-wrapped)...")
#models["RBF (u+d+coupling-wrapped)"], rbf_udcw_hp = rbf_fit_predict(Xudcw_train, C_train, Xudcw_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-udcw")
#summarize_hp("RBF (u+d+coupling-wrapped)", rbf_udcw_hp)
stage("  RBF (u+d+coupling-wrapped+severity)...")
models["RBF (u+d+coupling-wrapped+severity)"], rbf_udcws_hp = rbf_fit_predict(Xudcws_train, C_train, Xudcws_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-udcws")
summarize_hp("RBF (u+d+coupling-wrapped+severity)", rbf_udcws_hp)
#stage("  RBF (t only)...")
#models["RBF (t only)"], rbf_t_hp = rbf_fit_predict(Xt_train, C_train, Xt_val, ELLS, LAMBDAS, groups=train_groups, label="rbf-t")
#summarize_hp("RBF (t only)", rbf_t_hp)

# Baselines
models["Predict mean"] = np.zeros_like(C_res_val)  # zero coefficients == train mean


# 10. Results: summary table, per-mode plot, field maps
log("\n=== VALIDATION RESULTS (field-level error, v1 metric, up monitor only) ===")
log(f"{'Model':>35} | {'mean err %':>10} | {'median %':>9}")
log("-" * 60)
results = {}
for name, C_pred in models.items():
    recon = pca_reconstruct(C_pred, res_mean, res_comps)
    err = field_level_error(recon, residual_matrix[val_idx], res_mean)
    results[name] = err
    log(f"{name:>35} | {100*err.mean():>9.2f}% | {100*np.median(err):>8.2f}%")
log("-" * 60)
log(f"{'Ceiling (true C)':>35} | {100*ceiling.mean():>9.2f}% | {100*np.median(ceiling):>8.2f}%")
log("(100% == predicting the training mean; v1 scored Linear 89.4 / RBF 86.7 / MLP 98.3 on this metric)")
log("(down monitor dropped entirely -- up monitor only, see section 1)")
log("(CV used to select hyperparameters above is GROUPED by original sample -- see section 5b -- "
    "so these numbers should not benefit from the augmentation-leak that inflated earlier ungrouped runs)")

# 13. Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")