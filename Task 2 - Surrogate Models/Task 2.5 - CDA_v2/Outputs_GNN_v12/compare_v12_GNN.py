import os
import csv
import glob
import time
import zipfile
import json
import pickle
import numpy as np
import h5py
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator, interp1d
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)  # must be set before any JAX tracing
from LPA_Gaussian import build_isolated_pillar_solver  # single-pillar solver (JAX, vmapped)
from CDA_physics_v2 import coupling_matrix_um, solve_dipoles_batch  # coupled-dipole solve (NumPy only)

# Configuration
ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"
# Points at CDA_field_v2.py's output instead of LPA.py's -- schema-compatible (same
# diameters_nm/field_up/x_nm/y_nm keys), so every lpa_*-named variable below
# now holds CDA's propagated field, not LPA's; names left as-is (minimal diff).
LPA_FILENAME = "CDA_3x3_predicted_fields.npz"

# Physics constants for Tidy3D de-embedding
wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20 # Source (-0.20) to Interface (0.0)

train_fraction = 0.8
variance_threshold = 0.995
rng_seed = 0                      # same split seed as v1 for comparability

USE_AUGMENTATION = True           # auto-disabled if the consistency check fails
AUG_VERIFY_TOL = 0.03             # rel. error tolerance for augmentation check

# Per-node feature toggles, each independently ablatable by rerunning this
# script with the flag flipped and comparing val field-error in summary.txt
USE_ABSORPTION_FEATURE = False     # adds A(d) = 1 - T(d) - R(d) per pillar
USE_LOCAL_FIELD_FEATURE = False    # adds coupled-dipole local driving field E_local per pillar

# Sobol only uses 11 different values for the diameters.
N_T_GRID = 11
T_CACHE_FILE = "t_of_d_cache.npz"
SOBOL_INDEX_CACHE_FILE = "sobol_index_cache.json"   # hdf5 filename -> Sobol draw index, see first_n_sobol_files

# Set to an integer (e.g. 512) to use only the first N samples in Sobol draw
# order; set to None to use everything found in CACHE_DIR.
N_SAMPLES = 8192

OUT_DIR = f"{N_SAMPLES}_Outputs_Compare_v12_GNN"

# GNN architecture / training config. One fixed architecture rather than a
# hyperparameter grid (see section 10) -- retraining a neural net per
# (combo x CV fold), the way xgb_fit_predict/rbf_fit_predict do, would be far
# more expensive here than for trees/kernel ridge.
GNN_HIDDEN = 64            # node embedding width
GNN_MP_LAYERS = 3          # message-passing rounds (each lets every node see
                           # every other node directly on this fully-connected
                           # 9-node graph; more rounds add compositional
                           # depth, not reach)
GNN_HEAD_HIDDEN = 64       # readout MLP hidden width
GNN_LR = 1e-3              # constant for the whole run -- no decay or restarts
GNN_WEIGHT_DECAY = 3e-2    # raised from 1e-2 -- adam_step multiplies it by GNN_LR, so this is
                           # 3e-5 shrinkage per step. At 1e-2 the run still overfit after
                           # its best epoch (best inner-dev 12.00% @ epoch 160, inner-train
                           # 8.74% there; after it inner-train kept falling to 7.06% while
                           # inner-dev rose to 12.61%). Earlier, 1e-4 (1e-7 per step) was
                           # effectively off.
GNN_LOSS_WEIGHTING = "field"  # "field": all 2*n_modes outputs share one scale, so the loss
                              # is the squared field error inside the PCA subspace -- the
                              # numerator of the val tables' error, summed over samples (the
                              # tables also divide each sample by its own residual size);
                              # "per_mode": each output divided by its own inner-train std
                              # (the old behaviour -- small trailing modes count as much as
                              # the leading ones)
assert GNN_LOSS_WEIGHTING in ("field", "per_mode"), f"GNN_LOSS_WEIGHTING must be 'field' or 'per_mode', got {GNN_LOSS_WEIGHTING!r}"
GNN_GRAD_CLIP_NORM = 1.0   # global-norm gradient clip. Added because the run
                           # with local_field alone had a real loss spike at
                           # epoch 340 (train loss more than doubled in one epoch).
GNN_BATCH_SIZE = 256
GNN_MAX_EPOCHS = 900
GNN_PATIENCE = 100         # tunned down from 150
GNN_INNER_DEV_FRAC = 0.15  # fraction of train_idx (pre-augmentation) held out for early stopping
GNN_SEED = 0


_T0 = time.time()


def stage(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)

# Pillar-index <-> grid-position mapping. LPA.py's build_stairstep_field uses
# k = idx_x * n_array + idx_y. Tidy3D's structure order must share this convention.
# In this file's (row=y-rank, col=x-rank) convention that is TRANSPOSED=True.
# The augmentation consistency check below verifies it at runtime regardless.
PILLAR_ORDER_TRANSPOSED = True


os.makedirs(OUT_DIR, exist_ok=True)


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


# Tidy3D's Batch.run() names each download by its cloud task ID
# (fdve-<random uuid>.hdf5), so sorted filenames are a fixed shuffle of the
# Sobol draw order: slicing them gives a random N samples, not the first N.
# diameters.csv has the real order (Tidy3D.py appends rows as it draws them),
# and each file's JSON header holds the diameters it was built from, so every
# file is matched back to its CSV row. h5py reads only that header, not the
# field data. batch.hdf5 can't be used instead: each Tidy3D.py run rewrites
# it, so it only lists the last submission.
def _diam_key(diams_um):
    return tuple(round(float(d), 2) for d in diams_um)


def first_n_sobol_files(files, n, csv_path, cache_path):
    """The n files earliest in Sobol draw order, returned in their input order."""
    if n >= len(files):
        return list(files)
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    missing = [path for path in files if os.path.basename(path) not in cache]
    if missing:
        csv_index = {}
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                i = int(row["sample"].removeprefix("sample_"))
                k = _diam_key(row[f"pillar_{j}"] for j in range(9))
                if k in csv_index:  # Tidy3D.py's own duplicate check only covers one run's batch
                    raise ValueError(f"sample_{csv_index[k]} and sample_{i} have identical diameters {k}")
                csv_index[k] = i
        stage(f"  matching {len(missing)} hdf5 files to their diameters.csv rows (cached to {cache_path})...")
        for path in missing:
            with h5py.File(path, "r") as f:
                structures = json.loads(f["JSON_STRING"][()])["simulation"]["structures"][1:10]
            k = _diam_key(s["geometry"]["radius"] * 2 for s in structures)
            if k not in csv_index:
                raise ValueError(f"{os.path.basename(path)}: diameters {k} not found in {csv_path}")
            cache[os.path.basename(path)] = csv_index[k]
        tmp_path = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(cache, f)
        os.replace(tmp_path, cache_path)  # atomic: an interrupted write can't leave a truncated cache
    draw_idx = {path: cache[os.path.basename(path)] for path in files}
    if len(set(draw_idx.values())) != len(draw_idx):
        raise ValueError("two hdf5 files match the same diameters.csv row (duplicate download?)")
    keep = set(sorted(files, key=draw_idx.get)[:n])
    return [path for path in files if path in keep]


# Find all hdf5 files
all_files = glob.glob(os.path.join(CACHE_DIR, "*.hdf5"))

# Filter out the master batch metadata file
hdf5_files = sorted(f for f in all_files if not f.endswith("batch.hdf5"))

if N_SAMPLES is not None:
    n_available = len(hdf5_files)
    hdf5_files = first_n_sobol_files(hdf5_files, N_SAMPLES, os.path.join(CACHE_DIR, "diameters.csv"),
                                     SOBOL_INDEX_CACHE_FILE)
    stage(f"N_SAMPLES set: using the first {len(hdf5_files)} of {n_available} samples in Sobol draw order")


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
        raise RuntimeError(
            f"No matching LPA sample within {tol_nm} nm (nearest is {dists[best]:.3f} nm away) for "
            f"Tidy3D diameters {diam_nm}. Continuing would silently build this sample's residual label "
            "from a mismatched LPA reference field."
        )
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
# the rest of this script (PCA/SVD + GNN below), same fix as
# compare_v4_XGBoost.py and compare_v5.py. field_down is never read from the
# npz at all (down monitor dropped -- up monitor only, see section 1), so
# there's no lpa_field_down to free.
del lpa_field_up, lpa_data


# Train/validation split -- moved here (was section 4) so alpha_up below is
# fit on train only, not on val_idx. Same seed & logic as v1.
rng = np.random.default_rng(rng_seed)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * train_fraction))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])
log(f"Split: {len(train_idx)} train / {len(val_idx)} val")


# Scale/Normalise the Amplitudes of the 2 Models (alpha*amplitude(LPA) is similar to amplitude(Tidy3D))
# Fit on train_idx only -- alpha_up feeds into residual_fields_up = tidy - alpha*LPA for every sample,
# so fitting it on val_idx too would leak val data into the regression target itself.
def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)  # min |alpha*ref - tgt|


alpha_up = fit_global_scale(reference_fields_up[train_idx], tidy_fields_up[train_idx])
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
    ts, rs, Ts, Rs = [], [], [], []
    t_start = time.time()
    for ci, i in enumerate(range(0, n, chunk)):
        t_c, r_c, T_c, R_c = _solver(np.asarray(d_nm_array[i:i + chunk]))
        ts.append(np.asarray(t_c))
        rs.append(np.asarray(r_c))
        Ts.append(np.asarray(T_c))
        Rs.append(np.asarray(R_c))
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
    return np.concatenate(ts), np.concatenate(rs), np.concatenate(Ts), np.concatenate(Rs)


# Cache: the t(d)/r(d)/T(d)/R(d) table depends only on (d_min, d_max, N_T_GRID)
# and LPA.py's fixed design parameters. Reruns of this script skip the solve
# entirely. Older caches missing T_grid/R_grid (added for the absorption
# feature) are treated as stale.
t_grid = r_grid = T_grid = R_grid = None
if os.path.exists(T_CACHE_FILE):
    c = np.load(T_CACHE_FILE)
    have_TR = "T_grid" in c.files and "R_grid" in c.files
    if (have_TR and c["n"] == N_T_GRID and np.isclose(c["d_min"], d_min) and np.isclose(c["d_max"], d_max)):
        t_grid, r_grid, T_grid, R_grid = c["t_grid"], c["r_grid"], c["T_grid"], c["R_grid"]
        stage(f"  loaded t(d), r(d), T(d), R(d) from cache '{T_CACHE_FILE}' ({N_T_GRID} points)")
    else:
        reason = "missing T_grid/R_grid (stale pre-absorption-feature cache)" if not have_TR else "parameters differ"
        stage(f"  cache '{T_CACHE_FILE}' invalid ({reason}); recomputing")

if t_grid is None:
    t_grid, r_grid, T_grid, R_grid = solve_t_r(d_grid_nm)
    np.savez(T_CACHE_FILE, t_grid=t_grid, r_grid=r_grid, T_grid=T_grid, R_grid=R_grid,
             d_min=d_min, d_max=d_max, n=N_T_GRID)
    stage(f"  t(d), r(d), T(d), R(d) computed on {N_T_GRID} points and cached to '{T_CACHE_FILE}'")

# Interpolate t(d) and r(d) separately for real and imaginary parts (cubic)
_t_re = interp1d(d_grid_nm, t_grid.real, kind="cubic")
_t_im = interp1d(d_grid_nm, t_grid.imag, kind="cubic")
_r_re = interp1d(d_grid_nm, r_grid.real, kind="cubic")
_r_im = interp1d(d_grid_nm, r_grid.imag, kind="cubic")


# Absorption A(d) = 1 - T(d) - R(d)
_a_grid = 1.0 - T_grid - R_grid
_a_interp = interp1d(d_grid_nm, _a_grid, kind="cubic")


def t_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _t_re(d_nm) + 1j * _t_im(d_nm)


def r_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _r_re(d_nm) + 1j * _r_im(d_nm)


def a_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _a_interp(d_nm)


def u_features(diams_nm_matrix):
    """(n, 9) diameters -> (n, 36) real features
    [Re t_1..9, Im t_1..9, Re r_1..9, Im r_1..9].
    t drives the up-monitor LPA field, r drives the down-monitor LPA field"""
    t = t_of_d(diams_nm_matrix)
    r = r_of_d(diams_nm_matrix)
    return np.hstack([t.real, t.imag, r.real, r.imag])


# 4. Train/validation split -- moved up to section 2 (right before the
# alpha_up scale fit) so that fit isn't computed on val_idx. train_idx/val_idx
# are already defined above.


def flatten_field(f):
    return f.reshape(f.shape[0], -1)


residual_matrix = flatten_field(residual_fields_up)
lpa_matrix = flatten_field(reference_fields_up)


# 5. Symmetry augmentation machinery
# PITCH_NM/LATTICE_PERIOD_UM moved up here (from section 9, where only the GNN
# edge geometry used to need them) because the periodic-translation
# augmentation below now needs the true physical lattice period too.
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
    (sr, sc) are translations in pillar-pitches (0-2), wrapping mod 3 -- same
    toroidal convention as the wrapped edge geometry in section 9."""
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
    x=axis0, y=axis1. (x, y) must be that field's OWN coordinate grid, in
    the same units as PITCH_NM/1000."""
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
# an infinite periodic tiling of this 3x3 cell (36 ops total, up from the
# 4-op point-group-only version). AUG_OPS[0] must stay the true identity
# ("e_t00"): the consistency check in section 7 assumes it via AUG_OPS[1:].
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


log("\n=== LINEARITY CHECK: u-features -> CDA field (informative, not pass/fail) ===")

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
# LPA field on the validation set. A silent solver/ordering/scaling bug would
# go straight into u_features() (and hence every downstream model) with no
# warning if this check didn't run.
W_null = linear_fit(U_train, C_lpa_train)
C_lpa_val = pca_project(lpa_matrix[val_idx], lpa_mean, lpa_comps)
lpa_recon_val = pca_reconstruct(linear_predict(W_null, U_val), lpa_mean, lpa_comps)
null_err = field_level_error(lpa_recon_val, lpa_matrix[val_idx], lpa_mean)
lpa_ceiling = field_level_error(pca_reconstruct(C_lpa_val, lpa_mean, lpa_comps), lpa_matrix[val_idx], lpa_mean)
log(f"CDA-field PCA components ({variance_threshold*100:.1f}% of variance): {lpa_ncomp}")
log(f"u-feature dim: {U_train.shape[1]} (Re/Im t x9, Re/Im r x9)")
log(f"Linear-fit val error (u -> CDA field): {100*null_err.mean():.3f}%")
log(f"PCA truncation floor (true coeffs): {100*lpa_ceiling.mean():.3f}%")
NULL_OK = null_err.mean() < max(2.0 * lpa_ceiling.mean(), 0.02)
if NULL_OK:
    log("LOW residual coupling: CDA field is close to linear in isolated-pillar u-features here "
        "(unexpected for a coupled solve -- double check before reading too much into it).")
else:
    log(f"EXPECTED for a coupled solve ({100*null_err.mean():.2f}% vs floor {100*lpa_ceiling.mean():.2f}%): "
        "CDA's field is not linear in isolated-pillar u-features, unlike LPA's -- this measures how much "
        "inter-pillar coupling u-features alone miss, it is NOT a pipeline-bug signal the way it was for LPA.")


# 7. Augmentation consistency check (uses the fit above)
# For each op: permute a sample's diameters, predict its LPA field via that
# fit, and compare to the spatially-flipped original LPA field. Agreement
# validates (diameter permutation) x (field flip) jointly. PILLAR_ORDER_TRANSPOSED
# itself is verified separately and directly in section 9 (against Tidy3D's true
# structure geometry, not a model), so this check's job is narrower than it
# sounds: catching a composition-order bug in diam_perm/field_op.
# Errors are compared to baseline_err (the identity op's linear-fit error on
# the SAME check samples), not an absolute tolerance, because on a coupled
# (CDA) field that error is already large and expected (see section 6) --
# every op's raw error clusters near it regardless of correctness, so an
# absolute tolerance false-alarms on nonlinearity alone rather than on an
# actual bug. Comparing the excess over baseline isolates the latter.
if USE_AUGMENTATION:
    log("\n=== AUGMENTATION CONSISTENCY CHECK ===")
    # 64 random TRAINING samples and the baseline is the identity op's error on those same
    # samples -- so each op differs from it only in the mapping, not in which
    # samples or which split, and no val data feeds the on/off decision.
    check_ids = np.sort(np.random.default_rng(rng_seed).choice(train_idx, size=64, replace=False))
    _pred_id = pca_reconstruct(linear_predict(W_null, (u_features(tidy_diams_nm[check_ids]) - u_mean) / u_std),
                               lpa_mean, lpa_comps)
    _truth_id = lpa_matrix[check_ids]
    baseline_err = (np.linalg.norm(_pred_id - _truth_id, axis=1)
                    / np.linalg.norm(_truth_id - lpa_mean, axis=1)).mean()
    worst = 0.0
    for op in AUG_OPS[1:]:
        p = diam_perm(op)
        d_t = tidy_diams_nm[check_ids][:, p]
        U_t = (u_features(d_t) - u_mean) / u_std
        pred = pca_reconstruct(linear_predict(W_null, U_t), lpa_mean, lpa_comps)
        truth = np.stack([field_op(reference_fields_up[i], op, x_coords_up, y_coords_up) for i in check_ids]).reshape(len(check_ids), -1)
        err = np.linalg.norm(pred - truth, axis=1) / np.linalg.norm(truth - lpa_mean, axis=1)
        log(f"  op '{op}': mean rel error = {100*err.mean():.2f}% (baseline {100*baseline_err:.2f}%)")
        worst = max(worst, err.mean() - baseline_err)
    if worst > AUG_VERIFY_TOL:
        log(f"Augmentation check FAILED (worst excess over baseline {100*worst:.1f}% > {100*AUG_VERIFY_TOL:.0f}%).")
        log("  PILLAR_ORDER_TRANSPOSED is separately verified against true geometry above -- this points to "
            "a composition-order bug in diam_perm/field_op instead. Augmentation DISABLED.")
        USE_AUGMENTATION = False
    else:
        log(f"Augmentation check passed (errors within {100*AUG_VERIFY_TOL:.0f}pp of the identity op's "
            f"{100*baseline_err:.2f}% error on the same samples).")


# 7b. Inner train/dev split -- moved up from section 10 so the residual-PCA
# basis below can be fit on inner_train_idx only, excluding inner_dev_idx.
# Fitting it on the full train_idx (as v1 did) would leak inner_dev's own
# fields into the basis that inner_dev's early-stopping error is then scored
# against. val_idx is untouched either way.
_inner_k = max(2, round(1.0 / GNN_INNER_DEV_FRAC))
_inner_folds = grouped_folds(train_idx, k=_inner_k, seed=GNN_SEED)
inner_dev_idx = np.sort(train_idx[_inner_folds[0]])
inner_train_idx = np.sort(train_idx[np.concatenate(_inner_folds[1:])])
log(f"\n=== GNN INNER SPLIT ===")
log(f"Inner train / dev (drawn from the {len(train_idx)}-sample training set; "
    f"val_idx untouched): {len(inner_train_idx)} / {len(inner_dev_idx)}")


# 8. Residual PCA (basis from inner_train_idx only -- NOT train_idx as in v1;
# see the inner-split comment above for why)
log("\n=== RESIDUAL PCA ===")
res_mean, res_comps, res_ncomp = pca_fit(residual_matrix[inner_train_idx])
log(f"Residual PCA components ({variance_threshold*100:.1f}%): {res_ncomp}")
n_modes = res_ncomp

C_res_val = pca_project(residual_matrix[val_idx], res_mean, res_comps)
ceiling = field_level_error(
    pca_reconstruct(C_res_val, res_mean, res_comps), residual_matrix[val_idx], res_mean
)
log(f"Known-coefficient ceiling (best any surrogate can do): {100*ceiling.mean():.2f}%")


# 9. GNN graph structure: node positions and an all-pairs edge set, both fixed
# (independent of diameters -- the physical pillar grid never moves, only the
# diameters assigned to each node change per sample and under augmentation).
# This is the direct analogue of NEIGHBOR_PAIRS in XGBoost_up.py, generalized
# from 12-18 hand-picked edge-adjacent pairs to all 36 pairs (72 directed
# edges), with a learned edge function doing most of the coupling work.
# Section 10 below also feeds the edge function two explicit hand-engineered
# hints ported from XGBoost_up.py's coupling_features/severity_features
# (computed over all 72 edges here, not just the neighbor-adjacent subset) --
# see that section's comment for why they're kept despite the "let it learn"
# framing above.
node_pos_nm = np.zeros((9, 2))
for k in range(9):
    r, c = _pos(k)
    node_pos_nm[k] = [(c - 1) * PITCH_NM, (r - 1) * PITCH_NM]

# Ground-truth check: verifies PILLAR_ORDER_TRANSPOSED against Tidy3D's actual
# structure centers (sim_data is still the last-loaded hdf5 from section 1),
# added because section 7's augmentation check tests this same assumption
# only indirectly, through a linear model whose own baseline error is large
# for a coupled (CDA) field -- it can't tell "wrong mapping" apart from
# "nonlinear field" by itself. This check has no such confound: a mismatch
# here means node_pos_nm/edge geometry are wrong for every sample, not just
# augmented ones, so there's no safe fallback and it raises rather than logs.
_true_centers_nm = np.array([[s.geometry.center[0] * 1000, s.geometry.center[1] * 1000]
                              for s in sim_data.simulation.structures[1:10]])
_pos_err = np.max(np.abs(_true_centers_nm - node_pos_nm))
if _pos_err > 1.0:
    raise RuntimeError(
        f"PILLAR_ORDER_TRANSPOSED = {PILLAR_ORDER_TRANSPOSED} does not match the true pillar "
        f"geometry (max position error {_pos_err:.1f} nm) -- flip PILLAR_ORDER_TRANSPOSED and rerun."
    )
log(f"Pillar-position ground-truth check passed (TRANSPOSED = {PILLAR_ORDER_TRANSPOSED}, max error {_pos_err:.4g} nm)")

_EDGE_SRC, _EDGE_DST = np.array([(i, j) for i in range(9) for j in range(9) if i != j]).T
N_EDGES = len(_EDGE_SRC) # 9*8 = 72 directed edges (all pairs, incl. diagonals, no self-edges)

# Signed displacement (not just distance): the source is Ex-polarized, which
# breaks x/y symmetry, so a neighbor directly along x couples differently
# than one along y at the same distance -- the network needs direction, not
# just |gap|. Pitch-normalized so edge-adjacent distance = 1.0.
# Wrapped to the nearest periodic image: Tidy3D/LPA tile this 3x3 cell with
# periodic x/y boundaries, so column 0 and column 2 are 1 pitch apart across
# the boundary, not 2. On a 3-periodic lattice every offset
# then lands in {-1, 0, +1} pitches, which also makes the geometry invariant
# under the translation ops in AUG_OPS -- the open-grid offsets were not.
_edge_disp = ((node_pos_nm[_EDGE_DST] - node_pos_nm[_EDGE_SRC]) / PITCH_NM + 1) % 3 - 1
_edge_dist = np.linalg.norm(_edge_disp, axis=1, keepdims=True)
EDGE_STATIC_RAW = np.hstack([_edge_disp, _edge_dist])   # (E, 3), already in pitch units
EDGE_DIM = EDGE_STATIC_RAW.shape[1] # 3

# Dense (9, E) aggregation selector: AGG_SEL[i, e] = 1/8 iff edge e's
# destination is node i, else 0. Turns "sum/mean incoming messages per node"
# into a single einsum instead of a scatter/segment op -- simpler and more
# jit-friendly for a graph this small.
AGG_SEL = np.zeros((9, N_EDGES))
AGG_SEL[_EDGE_DST, np.arange(N_EDGES)] = 1.0 # for e in range(N_EDGES) --> AGG_SEL[_EDGE_DST(e), e] = 1
AGG_SEL /= AGG_SEL.sum(axis=1, keepdims=True)

_SRC = jnp.asarray(_EDGE_SRC)
_DST = jnp.asarray(_EDGE_DST)
_EDGE_STATIC = jnp.asarray(EDGE_STATIC_RAW)
_AGG_SEL = jnp.asarray(AGG_SEL)

log(f"\n=== GNN GRAPH STRUCTURE ===")
log(f"9 nodes, {N_EDGES} directed edges (all pairs, incl. diagonals), {EDGE_DIM} static edge features")


# 10. Per-node features (the inner train/dev split itself now lives above, in
# section 7b, so the residual-PCA basis in section 8 can be fit on
# inner_train_idx only).
# Model selection here is a single held-out split, not full grouped k-fold CV
# like xgb_fit_predict/rbf_fit_predict use: retraining a neural net per
# (hyperparameter combo x fold) would multiply training cost far more than it
# does for trees/kernel ridge, so this script fixes one architecture (GNN_*
# constants above) and only needs one held-out slice to know when to stop
# training. val_idx is never touched here -- inner_dev is carved out of
# train_idx, before augmentation, exactly like the outer split carves val_idx
# out of the full dataset.


def build_augmented(idx):
    """Same symmetry-augmentation logic as section 5's training-set builder
    in XGBoost, applied to an arbitrary index subset."""
    aug_d, aug_up = [], []
    for op in AUG_OPS:
        p = diam_perm(op)
        aug_d.append(tidy_diams_nm[idx][:, p])
        aug_up.append(np.stack([field_op(residual_fields_up[i], op, x_coords_up, y_coords_up) for i in idx]))
    return np.vstack(aug_d), flatten_field(np.vstack(aug_up))


if USE_AUGMENTATION:
    d_inner_train_nm, residual_inner_train_matrix = build_augmented(inner_train_idx)
    log(f"Inner-train augmented: {len(inner_train_idx)} -> {d_inner_train_nm.shape[0]} samples (x{len(AUG_OPS)})")
else:
    d_inner_train_nm = tidy_diams_nm[inner_train_idx]
    residual_inner_train_matrix = residual_matrix[inner_train_idx]
    log("Augmentation OFF: training on original samples only.")

d_inner_dev_nm = tidy_diams_nm[inner_dev_idx]      # never augmented -- mirrors val_idx
residual_inner_dev_matrix = residual_matrix[inner_dev_idx]
d_val_nm = tidy_diams_nm[val_idx]

C_inner_train = pca_project(residual_inner_train_matrix, res_mean, res_comps)

# Only the canonical (un-augmented) rows are needed from here on (train-err
# diagnostic in section 12); copying them and dropping the ~14.5 GB augmented
# matrix keeps it out of memory for the whole training loop.
residual_inner_train_canon_matrix = residual_inner_train_matrix[:len(inner_train_idx)].copy()
del residual_inner_train_matrix

C_inner_dev = pca_project(residual_inner_dev_matrix, res_mean, res_comps)
log(f"Residual-PCA target dim: {n_modes} complex modes ({2*n_modes} real outputs)")


# Coupled-dipole local driving field: the field pillar i actually
# sees from its NEIGHBORS only, with its own self-image term (G's diagonal) removed.
_Gxx, _Gxy, _Gyy = coupling_matrix_um(wl)            # each (9, 9) complex, incl. diagonal self-image term
_offdiag_mask = 1.0 - np.eye(9)                      # zero the diagonal -- self term excluded by design
_Gxx_offdiag = _Gxx * _offdiag_mask
_Gxy_offdiag = _Gxy * _offdiag_mask                  # == Gyx_offdiag (see CDA_physics_v2.green_xy)
_Gyy_offdiag = _Gyy * _offdiag_mask


# Under CDA_physics_v2's vector (cross-polarization) solve, this is now a genuine
# 2-component field per pillar:
#   E_local_x,i = e_inc + sum_{j!=i} [Gxx_ij * p_x,j + Gxy_ij * p_y,j]
#   E_local_y,i =         sum_{j!=i} [Gyx_ij * p_x,j + Gyy_ij * p_y,j]
def local_field(diams_nm_matrix, e_inc=1.0):
    """(n, 9) diameters -> (e_local_x, e_local_y), each (n, 9) complex."""
    p = solve_dipoles_batch(diams_nm_matrix, t_of_d, wl)   # (n, 18) complex: [p_x_1..9, p_y_1..9]
    p_x, p_y = p[:, :9], p[:, 9:]
    e_local_x = e_inc + p_x @ _Gxx_offdiag.T + p_y @ _Gxy_offdiag.T
    e_local_y = p_x @ _Gxy_offdiag.T + p_y @ _Gyy_offdiag.T
    return e_local_x, e_local_y


# Per-node features: each pillar's own diameter and its isolated-pillar
# t(d)/r(d) response -- the same physics inputs as XGBoost_up.py's
# u_features(), just kept per-node instead of flattened -- plus two optional
# additions, each independently toggled above: absorption A(d) (still from
# the ISOLATED single-pillar solve) and the coupled-dipole local field
# E_local (the one per-node feature that carries explicit inter-pillar
# coupling - now BOTH components). Beyond these,
# inter-pillar coupling is left to the message-passing layers below
# (section 11) and the two explicit per-edge hints in
# edge_pair_features_raw (coupling-wrapped gap/product, severity alignment).
def node_features_raw(diams_nm_matrix):
    """(n, 9) diameters -> (n, 9, NF_DIM) [d, Re t, Im t, Re r, Im r,
    A?, Re E_local_x?, Im E_local_x?, Re E_local_y?, Im E_local_y?] per node
    (A?/E_local? columns present iff their USE_*_FEATURE flag is on)."""
    t = t_of_d(diams_nm_matrix)
    r = r_of_d(diams_nm_matrix)
    cols = [diams_nm_matrix, t.real, t.imag, r.real, r.imag]
    if USE_ABSORPTION_FEATURE:
        cols.append(a_of_d(diams_nm_matrix))
    if USE_LOCAL_FIELD_FEATURE:
        e_local_x, e_local_y = local_field(diams_nm_matrix)
        cols.extend([e_local_x.real, e_local_x.imag, e_local_y.real, e_local_y.imag])
    return np.stack(cols, axis=-1)


NF_DIM = 5 + int(USE_ABSORPTION_FEATURE) + 4 * int(USE_LOCAL_FIELD_FEATURE)
_nf_train_raw = node_features_raw(d_inner_train_nm)
# Stats pooled across all 9 nodes (not per-node-index): the node encoder below
# shares its weights across nodes, so it should see one consistent scale, not
# 9 position-specific ones -- unlike Xd_train/Xu_train in
# XGBoost_up.py, which give each of the 9 diameter columns its
# own (position-specific) mean/std because that script has no weight sharing.
_NF_MEAN = _nf_train_raw.mean(axis=(0, 1), keepdims=True)
_NF_STD = _nf_train_raw.std(axis=(0, 1), keepdims=True)
_NF_STD[_NF_STD == 0] = 1.0


def node_features(diams_nm_matrix):
    return (node_features_raw(diams_nm_matrix) - _NF_MEAN) / _NF_STD


def global_features_raw(diams_nm_matrix):
    """(n, 9) diameters -> (n, N_GLOBAL) [mean(d), std(d), mean(|t(d)|)]
    whole-sample summary scalars, fed directly into the head (see
    gnn_forward) rather than left for message-passing + the fixed-order
    concatenation readout to reconstruct implicitly."""
    d = diams_nm_matrix
    t = t_of_d(d)
    return np.stack([d.mean(axis=1), d.std(axis=1), np.abs(t).mean(axis=1)], axis=-1)


N_GLOBAL = 3
# mean(d)/std(d)/mean(|t(d)|) are exact invariants of every AUG_OPS
# permutation (each op only reorders which of the 9 diameters sits at which
# node; it never changes the underlying set of 9 values) -- so fitting
# these stats needs only the un-augmented inner-train diameters, not the
# full (possibly 36x) augmented d_inner_train_nm, for an identical result
# at a fraction of the cost.
_gf_train_raw = global_features_raw(tidy_diams_nm[inner_train_idx])
_GF_MEAN = _gf_train_raw.mean(axis=0, keepdims=True)
_GF_STD = _gf_train_raw.std(axis=0, keepdims=True)
_GF_STD[_GF_STD == 0] = 1.0


def global_features(diams_nm_matrix):
    return (global_features_raw(diams_nm_matrix) - _GF_MEAN) / _GF_STD


# Per-directed-edge hint features, ported from XGBoost_up.py's
# coupling_features (gap, diameter product) and severity_features (near-null
# t/r alignment) -- computed here over ALL 72 directed edges rather than only
# the 12-18 hand-picked edge-adjacent pairs XGBoost_up.py used, to match this
# graph's all-pairs scope. Both are derived from RAW (un-standardized) per-
# pillar diameters/t(d)/r(d), gathered by edge via _EDGE_SRC/_EDGE_DST,
# rather than from the node encoder's embedding h used inside gnn_forward:
#   - severity's alignment(A,B) = |A+B|/(|A|+|B|) is a near-singular rational
#     function of the raw complex t/r that edge_mlp has no other way to see
#     -- it only receives h_i,h_j, a lossy learned compression, so recovering
#     this implicitly would need the near-singularity to survive both
#     node_encoder's compression and a second MLP hop.
#   - coupling's gap/product, by contrast, is in principle reconstructible by
#     edge_mlp from the raw d_i,d_j it already receives elsewhere in edge_in
#     (see gnn_forward) -- it's a weaker case, kept mainly because the
#     equivalent hand-crafted feature measurably helped XGBoost_up.py's
#     per-mode fits and the downside of a redundant input here is negligible.
def edge_pair_features_raw(diams_nm_matrix):
    """(n, 9) diameters -> (n, E, 4) per-directed-edge
    [gap, diameter product, t-alignment, r-alignment]."""
    d = diams_nm_matrix
    t, r = t_of_d(d), r_of_d(d)
    d_i, d_j = d[:, _EDGE_SRC], d[:, _EDGE_DST]
    gap = PITCH_NM - (d_i + d_j) / 2.0
    prod = d_i * d_j

    def align(c):
        A, B = c[:, _EDGE_SRC], c[:, _EDGE_DST]
        return np.abs(A + B) / (np.abs(A) + np.abs(B) + 1e-12)  # guards the near-null (A,B -> 0) singularity

    return np.stack([gap, prod, align(t), align(r)], axis=-1)


EP_DIM = 4
_ep_train_raw = edge_pair_features_raw(d_inner_train_nm)
# Stats pooled across all 72 edges, same rationale as _NF_MEAN/_NF_STD above:
# edge_mlp's weights are shared across edges, so it needs one consistent
# scale rather than 72 edge-specific ones.
_EP_MEAN = _ep_train_raw.mean(axis=(0, 1), keepdims=True)
_EP_STD = _ep_train_raw.std(axis=(0, 1), keepdims=True)
_EP_STD[_EP_STD == 0] = 1.0


def edge_pair_features(diams_nm_matrix):
    return (edge_pair_features_raw(diams_nm_matrix) - _EP_MEAN) / _EP_STD


def complex_to_stacked(C):
    return np.hstack([C.real, C.imag])


def stacked_to_complex(C_stacked):
    n = C_stacked.shape[1] // 2
    return C_stacked[:, :n] + 1j * C_stacked[:, n:]


# 11. GNN model: a shared message-passing trunk over the 9-node/72-edge graph
# from section 9, followed by a SINGLE joint head predicting all n_modes
# residual-PCA coefficients at once (as [Re_0..Re_{m-1}, Im_0..Im_{m-1}], via
# complex_to_stacked/stacked_to_complex above). One shared trunk rather than
# xgb_fit_predict/rbf_fit_predict's per-mode-independent fits: the coupling
# physics driving every mode is the same, so a shared representation should be
# more sample-efficient than relearning it 9 separate times.
#
# Readout concatenates all 9 final node embeddings in FIXED canonical order
# (not a permutation-invariant pool like sum/mean) -- swapping the center
# pillar's diameter with a corner's is not a symmetry of this problem (unlike
# the mx/my/c2 ops the augmentation above exploits), so the model must be able
# to tell nodes apart by position, not just by their multiset of states.
#
# optax/flax are not installed in this environment; the model and data here
# are tiny (tens of thousands of rows, a few thousand parameters), so a
# minimal hand-rolled Adam is simplest.
def _init_linear(key, n_in, n_out):
    k_w, _ = jax.random.split(key)
    W = jax.random.normal(k_w, (n_in, n_out)) * np.sqrt(2.0 / n_in)
    b = jnp.zeros((n_out,))
    return {"W": W, "b": b}


def _init_mlp(key, dims):
    """dims = [in, hidden, ..., out] -> one linear-layer param dict per layer."""
    keys = jax.random.split(key, len(dims) - 1)
    return [_init_linear(k, dims[i], dims[i + 1]) for i, k in enumerate(keys)]


def _mlp_apply(layers, x):
    for layer in layers[:-1]:
        x = jax.nn.gelu(x @ layer["W"] + layer["b"])
    last = layers[-1]
    return x @ last["W"] + last["b"]


def init_gnn_params(seed, node_in_dim, n_modes_, hidden=GNN_HIDDEN, mp_layers=GNN_MP_LAYERS,
                     head_hidden=GNN_HEAD_HIDDEN, edge_dim=EDGE_DIM, edge_pair_dim=EP_DIM,
                     n_global=N_GLOBAL):
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 2 + 2 * mp_layers)
    params = {
        "node_encoder": _init_mlp(keys[0], [node_in_dim, hidden, hidden]),
        "head": _init_mlp(keys[1], [9 * hidden + n_global, head_hidden, head_hidden, 2 * n_modes_]),
        "mp_layers": [],
    }
    for L in range(mp_layers):
        edge_mlp = _init_mlp(keys[2 + 2 * L], [2 * hidden + edge_dim + 2 + edge_pair_dim, hidden, hidden])
        node_mlp = _init_mlp(keys[3 + 2 * L], [2 * hidden, hidden, hidden])
        params["mp_layers"].append({"edge_mlp": edge_mlp, "node_mlp": node_mlp})
    return params


def gnn_forward(params, node_feats, edge_pair_feats, global_feats):
    """node_feats: (B, 9, NF_DIM) standardized; edge_pair_feats: (B, E, EP_DIM)
    standardized (see section 10); global_feats: (B, N_GLOBAL) standardized
    whole-sample summary scalars (see global_features()) -> (B, 2*n_modes)
    stacked [Re_0..Re_{m-1}, Im_0..Im_{m-1}] predictions."""
    h = _mlp_apply(params["node_encoder"], node_feats)          # (B, 9, H)
    d_col = node_feats[:, :, 0:1]                                # standardized diameter, (B, 9, 1)
    for layer in params["mp_layers"]:
        h_i = h[:, _SRC, :]                                      # (B, E, H)
        h_j = h[:, _DST, :]                                      # (B, E, H)
        d_i = d_col[:, _SRC, :]
        d_j = d_col[:, _DST, :]
        e_static = jnp.broadcast_to(_EDGE_STATIC, (h.shape[0],) + _EDGE_STATIC.shape)
        edge_in = jnp.concatenate([h_i, h_j, e_static, d_i, d_j, edge_pair_feats], axis=-1)
        m = _mlp_apply(layer["edge_mlp"], edge_in)                # (B, E, H) messages
        agg = jnp.einsum("ie,bef->bif", _AGG_SEL, m)              # (B, 9, H) mean over each node's 8 neighbors
        node_in = jnp.concatenate([h, agg], axis=-1)              # (B, 9, 2H)
        h = h + _mlp_apply(layer["node_mlp"], node_in)             # residual update
    h_flat = h.reshape(h.shape[0], -1)                            # (B, 9*H) -- fixed canonical node order
    head_in = jnp.concatenate([h_flat, global_feats], axis=-1)   # (B, 9*H + N_GLOBAL)
    return _mlp_apply(params["head"], head_in)


def make_loss_fn(y_scale):
    """MSE on the 2*n_modes stacked targets, each divided by y_scale before
    squaring. With GNN_LOSS_WEIGHTING = "field", y_scale is one shared value,
    so the loss is the squared field error inside the PCA subspace -- the val
    tables' numerator (they also divide each sample by its own residual size
    before averaging). With "per_mode", each output uses its own
    inner-train std, so every mode counts equally regardless of its size
    (fine for xgb/rbf's independent per-mode fits, but here all outputs share
    one network, so the weighting decides where its capacity goes)."""
    def loss_fn(params, node_feats, edge_pair_feats, global_feats, y_true):
        y_pred = gnn_forward(params, node_feats, edge_pair_feats, global_feats)
        resid = (y_pred - y_true) / y_scale
        return jnp.mean(resid ** 2)
    return loss_fn


# Hand-rolled Adam + decoupled weight decay.
def adam_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": 0}


def clip_grad_norm(grads, max_norm=GNN_GRAD_CLIP_NORM):
    """Scales the WHOLE gradient tree by one factor so its global L2 norm
    never exceeds max_norm, leaving it untouched below that -- a standard
    safeguard against a single bad batch producing an outsized update, not a
    per-parameter clip (which would distort the relative direction of the
    gradient)."""
    leaves = jax.tree_util.tree_leaves(grads)
    global_norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in leaves))
    scale = jnp.minimum(1.0, max_norm / (global_norm + 1e-6))
    return jax.tree_util.tree_map(lambda g: g * scale, grads)


def adam_step(params, grads, state, lr=GNN_LR, b1=0.9, b2=0.999, eps=1e-8, weight_decay=GNN_WEIGHT_DECAY):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1 - b1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1 - b2) * (g ** 2), state["v"], grads)
    m_hat = jax.tree_util.tree_map(lambda m_: m_ / (1 - b1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda v_: v_ / (1 - b2 ** t), v)
    updates = jax.tree_util.tree_map(lambda mh, vh: lr * mh / (jnp.sqrt(vh) + eps), m_hat, v_hat)
    new_params = jax.tree_util.tree_map(lambda p, u: p - u - lr * weight_decay * p, params, updates)
    return new_params, {"m": m, "v": v, "t": t}


# 12. Train, early-stop on inner-dev, evaluate once on val_idx.
Y_inner_train = complex_to_stacked(C_inner_train)      # (n, 2*n_modes)
Y_inner_dev = complex_to_stacked(C_inner_dev)
y_scale_np = Y_inner_train.std(axis=0)
y_scale_np[y_scale_np == 0] = 1.0

# Variance share of each complex mode (Var Re + Var Im): how uneven the modes
# are, i.e. how far a "per_mode" loss is from the field error. Logged before
# training starts, so it shows up early in the run.
_y_var = Y_inner_train.var(axis=0)
_mode_var = _y_var[:n_modes] + _y_var[n_modes:]
log("Residual-mode variance share (inner-train): "
    + ", ".join(f"{100*v:.1f}%" for v in _mode_var / _mode_var.sum()))

# Spread of per-sample residual size ||r - res_mean|| (the val metric's
# denominator): the loss sums squared errors, the metric divides each sample by
# this, so a wide spread means the two weight samples very differently.
_res_size = np.linalg.norm(residual_matrix[inner_train_idx] - res_mean, axis=1)
log("Residual size across inner-train samples (5th / 95th percentile, relative to median): "
    f"{np.percentile(_res_size, 5) / np.median(_res_size):.2f} / "
    f"{np.percentile(_res_size, 95) / np.median(_res_size):.2f}")

if GNN_LOSS_WEIGHTING == "field":
    # Orthonormal PCA basis: sum of squared coefficient errors == squared field
    # error, so one shared scale keeps that weighting; the RMS std keeps the
    # loss starting near 1, like "per_mode" does.
    y_scale_np = np.full_like(y_scale_np, np.sqrt(np.mean(y_scale_np ** 2)))
log(f"Loss weighting: {GNN_LOSS_WEIGHTING}")

y_scale = jnp.asarray(y_scale_np)

X_inner_train = node_features(d_inner_train_nm)   # (n, 9, NF_DIM), standardized
X_inner_dev = node_features(d_inner_dev_nm)
X_val = node_features(d_val_nm)

E_inner_train = edge_pair_features(d_inner_train_nm)   # (n, E, EP_DIM), standardized
E_inner_dev = edge_pair_features(d_inner_dev_nm)
E_val = edge_pair_features(d_val_nm)

G_inner_train = global_features(d_inner_train_nm)   # (n, N_GLOBAL), standardized
G_inner_dev = global_features(d_inner_dev_nm)
G_val = global_features(d_val_nm)

# Canonical (non-augmented) inner-train arrays, used only for the overfitting
# diagnostic logged below (inner-train error next to inner-dev error; logging
# only -- early stopping reads dev_err alone). Built the same way as
# d_inner_dev_nm/X_inner_dev, so the two numbers are comparable. The first
# len(inner_train_idx) rows are the originals: build_augmented() stacks one
# block per AUG_OPS entry, and AUG_OPS[0] ("e_t00") is the identity.
n_canon = len(inner_train_idx)
X_inner_train_canon = X_inner_train[:n_canon]
E_inner_train_canon = E_inner_train[:n_canon]
G_inner_train_canon = G_inner_train[:n_canon]

loss_fn = make_loss_fn(y_scale)


@jax.jit
def train_step(params, opt_state, xb, eb, gb, yb, lr):
    loss, grads = jax.value_and_grad(loss_fn)(params, xb, eb, gb, yb)
    grads = clip_grad_norm(grads)
    params, opt_state = adam_step(params, grads, opt_state, lr=lr)
    return params, opt_state, loss


@jax.jit
def _forward_jit(params, x, e, g):
    return gnn_forward(params, x, e, g)


def predict_C(params, x, e, g):
    y = np.asarray(_forward_jit(params, jnp.asarray(x), jnp.asarray(e), jnp.asarray(g)))
    return stacked_to_complex(y)


params = init_gnn_params(GNN_SEED, NF_DIM, n_modes)
opt_state = adam_init(params)
n_param = sum(int(np.prod(p.shape)) for p in jax.tree_util.tree_leaves(params))

stage(f"Training GNN: {n_param} parameters, {X_inner_train.shape[0]} inner-train rows, "
      f"{X_inner_dev.shape[0]} inner-dev rows")

Xit_j = jnp.asarray(X_inner_train)
Eit_j = jnp.asarray(E_inner_train)
Git_j = jnp.asarray(G_inner_train)
Yit_j = jnp.asarray(Y_inner_train)
n_inner = X_inner_train.shape[0]
rng_train = np.random.default_rng(GNN_SEED)

best_dev_err = np.inf
best_params = params
best_epoch = 0
epochs_since_improve = 0

for epoch in range(GNN_MAX_EPOCHS):
    perm = rng_train.permutation(n_inner)
    epoch_loss = 0.0
    for start in range(0, n_inner, GNN_BATCH_SIZE):
        bidx = perm[start:start + GNN_BATCH_SIZE]
        params, opt_state, loss = train_step(params, opt_state, Xit_j[bidx], Eit_j[bidx], Git_j[bidx], Yit_j[bidx], GNN_LR)
        epoch_loss += float(loss) * len(bidx)
    epoch_loss /= n_inner

    C_dev_pred = predict_C(params, X_inner_dev, E_inner_dev, G_inner_dev)
    dev_err = field_level_error(
        pca_reconstruct(C_dev_pred, res_mean, res_comps), residual_inner_dev_matrix, res_mean
    ).mean()

    if dev_err < best_dev_err - 1e-5:
        best_dev_err = dev_err
        best_params = params
        best_epoch = epoch + 1
        epochs_since_improve = 0
    else:
        epochs_since_improve += 1

    if (epoch + 1) % 10 == 0 or epoch == 0:
        C_train_pred = predict_C(params, X_inner_train_canon, E_inner_train_canon, G_inner_train_canon)
        train_err = field_level_error(
            pca_reconstruct(C_train_pred, res_mean, res_comps), residual_inner_train_canon_matrix, res_mean
        ).mean()
        log(f"[{time.time() - _T0:7.1f}s]   epoch {epoch+1}/{GNN_MAX_EPOCHS}: train loss {epoch_loss:.4f}, "
            f"inner-train field err {100*train_err:.2f}%, "
            f"inner-dev field err {100*dev_err:.2f}% (best {100*best_dev_err:.2f}% @ epoch {best_epoch})")

    if epochs_since_improve >= GNN_PATIENCE:
        log(f"[{time.time() - _T0:7.1f}s]   early stop at epoch {epoch+1} (no improvement for {GNN_PATIENCE} epochs)")
        break

log(f"\n=== GNN TRAINING ===")
C_train_best = predict_C(best_params, X_inner_train_canon, E_inner_train_canon, G_inner_train_canon)
best_train_err = field_level_error(
    pca_reconstruct(C_train_best, res_mean, res_comps), residual_inner_train_canon_matrix, res_mean
).mean()
log(f"{n_param} parameters. Best inner-dev field error: {100*best_dev_err:.2f}% (epoch {best_epoch}), "
    f"inner-train field err at that epoch: {100*best_train_err:.2f}%")

# 12a. Save the trained GNN (best inner-dev epoch) plus everything needed to
# rebuild its predictions elsewhere (e.g. an inverse-design script) without
# retraining: weights alone aren't enough -- the feature standardisation, graph
# arrays, residual-PCA basis, alpha_up and the t(d) table are all part of the
# model. Wrapped so a failed save only logs a warning instead of killing the
# run before the validation results below.
MODEL_DIR = os.path.join(OUT_DIR, "gnn_model")
try:
    os.makedirs(MODEL_DIR, exist_ok=True)
    for _fname in ("params.pkl", "model_data.npz", "val_fields.npz", "config.json"):
        if os.path.exists(os.path.join(MODEL_DIR, _fname)):
            os.remove(os.path.join(MODEL_DIR, _fname))   # a save failing partway can't leave another run's files
    with open(os.path.join(MODEL_DIR, "params.pkl"), "wb") as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, best_params), f)
    np.savez(
        os.path.join(MODEL_DIR, "model_data.npz"),
        # feature standardisation (fit on inner-train)
        nf_mean=_NF_MEAN, nf_std=_NF_STD, ep_mean=_EP_MEAN, ep_std=_EP_STD,
        gf_mean=_GF_MEAN, gf_std=_GF_STD,
        # fixed graph structure (section 9)
        edge_src=_EDGE_SRC, edge_dst=_EDGE_DST, edge_static=EDGE_STATIC_RAW,
        agg_sel=AGG_SEL, node_pos_nm=node_pos_nm,
        # full field = alpha_up*LPA + res_mean + C @ res_comps
        res_mean=res_mean, res_comps=res_comps, alpha_up=alpha_up,
        # isolated-pillar table the node features interpolate (section 3)
        d_grid_nm=d_grid_nm, t_grid=t_grid, r_grid=r_grid, T_grid=T_grid, R_grid=R_grid,
        # cropped Tidy3D grid every field above lives on
        x_coords_up=x_coords_up, y_coords_up=y_coords_up,
        # all samples' diameters (this script's sorted order) and the splits
        tidy_diams_nm=tidy_diams_nm, train_idx=train_idx, val_idx=val_idx,
        inner_train_idx=inner_train_idx, inner_dev_idx=inner_dev_idx,
        # phase factor applied to every raw Tidy3D field in section 1 -- a new raw target needs it too
        tidy3d_correction=correction,
    )
    np.savez(
        os.path.join(MODEL_DIR, "val_fields.npz"),
        tidy_val=tidy_fields_up[val_idx],            # Tidy3D targets, cropped grid
        reference_val=reference_fields_up[val_idx],  # alpha_up*CDA on the same grid
        C_val_pred=predict_C(best_params, X_val, E_val, G_val),  # for an exact per-sample check of any rebuild
    )
    with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
        json.dump({
            "GNN_HIDDEN": GNN_HIDDEN, "GNN_MP_LAYERS": GNN_MP_LAYERS, "GNN_HEAD_HIDDEN": GNN_HEAD_HIDDEN,
            "NF_DIM": NF_DIM, "EP_DIM": EP_DIM, "EDGE_DIM": EDGE_DIM, "N_GLOBAL": N_GLOBAL,
            "n_modes": int(n_modes), "PITCH_NM": PITCH_NM, "d_min": d_min, "d_max": d_max,
            "PILLAR_ORDER_TRANSPOSED": PILLAR_ORDER_TRANSPOSED,
            "USE_ABSORPTION_FEATURE": USE_ABSORPTION_FEATURE,
            "USE_LOCAL_FIELD_FEATURE": USE_LOCAL_FIELD_FEATURE,
            "USE_AUGMENTATION": USE_AUGMENTATION,
            "GNN_LOSS_WEIGHTING": GNN_LOSS_WEIGHTING, "GNN_WEIGHT_DECAY": GNN_WEIGHT_DECAY,
            "GNN_LR": GNN_LR, "LPA_FILENAME": LPA_FILENAME,
            "best_epoch": int(best_epoch), "best_inner_dev_err": float(best_dev_err),
        }, f, indent=2)
    log(f"Saved trained GNN (epoch {best_epoch}) and its preprocessing to ./{MODEL_DIR}/")
except Exception as e:
    log(f"WARNING: saving the trained GNN failed ({e!r}) -- continuing to validation without it")

# Final validation -- val_idx untouched throughout training/early-stopping.
C_gnn_val = predict_C(best_params, X_val, E_val, G_val)

models = {}
models["GNN (all-pairs, joint)"] = C_gnn_val
models["Predict mean"] = np.zeros_like(C_res_val)

log("\n=== VALIDATION RESULTS (field-level error, v1 metric, up monitor only) ===")
log(f"{'Model':>23} | {'mean err %':>10} | {'median %':>9}")
log("-" * 48)
for name, C_pred in models.items():
    recon = pca_reconstruct(C_pred, res_mean, res_comps)
    err = field_level_error(recon, residual_matrix[val_idx], res_mean)
    log(f"{name:>23} | {100*err.mean():>9.2f}% | {100*np.median(err):>8.2f}%")
log("-" * 48)
log(f"{'Ceiling (true C)':>23} | {100*ceiling.mean():>9.2f}% | {100*np.median(ceiling):>8.2f}%")
log("(100% == predicting the training mean; compare against grouped_comparison_XGBoost.py / "
    "grouped_comparison_RBF.py's tables)")
log("(down monitor dropped entirely -- up monitor only, see section 1)")
log("(model selection here is a single grouped train/inner-dev split, not full k-fold CV -- "
    "see section 7b -- since retraining a neural net per CV fold is far more expensive than for "
    "trees/kernel ridge; val_idx itself was never touched during training or early stopping)")

# Also written here, not only at the end, so a crash in the full-field table
# below can't lose the training log and residual results above.
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")

# 12b. Same validation, scored on the full Tidy3D field instead of the residual.
# Added alongside the residual table above, which is unchanged. Full-field
# prediction = alpha_up*LPA + reconstructed residual, scored with the same
# field_level_error: once against the inner-train mean Tidy3D field (the
# residual metric's formula applied to the full field -- same numerator, but
# divided by the Tidy3D field's spread, not the residual's) and once against
# zero (plain relative error).
tidy_matrix = flatten_field(tidy_fields_up)  # cropped in section 2, same pixels as residual_matrix
tidy_val = tidy_matrix[val_idx]
tidy_mean = tidy_matrix[inner_train_idx].mean(axis=0, keepdims=True)  # same subset as res_mean
lpa_val = lpa_matrix[val_idx]  # already alpha_up-scaled and cropped


def log_full_field_row(name, recon_res):
    recon_full = lpa_val + recon_res
    err_rel = field_level_error(recon_full, tidy_val, 0.0)
    err_vs_mean = field_level_error(recon_full, tidy_val, tidy_mean)
    log(f"{name:>23} | {100*err_rel.mean():>9.2f}% | {100*np.median(err_rel):>8.2f}% | "
        f"{100*err_vs_mean.mean():>13.2f}% | {100*np.median(err_vs_mean):>12.2f}%")


log("\n=== VALIDATION RESULTS (field-level error, full Tidy3D field, up monitor only) ===")
log(f"{'Model':>23} | {'rel mean %':>10} | {'rel med %':>9} | {'vs-mean mean %':>14} | {'vs-mean med %':>13}")
log("-" * 81)
for name, C_pred in models.items():
    log_full_field_row(name, pca_reconstruct(C_pred, res_mean, res_comps))
log_full_field_row("LPA only (residual=0)", np.zeros_like(tidy_val))
log("-" * 81)
log_full_field_row("Ceiling (true C)", pca_reconstruct(C_res_val, res_mean, res_comps))
log("(rel = ||pred - tidy|| / ||tidy||; vs-mean = ||pred - tidy|| / ||tidy - inner-train mean tidy||, "
    "i.e. the residual table's metric applied to the full field -- 100% == predicting the mean Tidy3D field)")
log("('Predict mean' here = alpha_up*LPA + mean residual; 'LPA only' = alpha_up*LPA with no correction)")

# 13. Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")
