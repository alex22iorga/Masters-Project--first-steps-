import os
import glob
import time
import zipfile
from itertools import combinations
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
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
RUN_DESIGN_QUALITY_CHECK = True   # is the training set i.i.d. random or space-filling (LHS-like)?

# Sobol only uses 11 different values for the diameters.
N_T_GRID = 11
T_CACHE_FILE = "t_of_d_cache.npz"

# Set to an integer (e.g. 512) to use only the first N samples from the
# dataset; set to None to use everything found in CACHE_DIR.
N_SAMPLES = 1024

OUT_DIR = f"{N_SAMPLES}_Outputs_Checks_Before"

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
        log(f"WARNING: nearest LPA sample is {dists[best]:.3f} nm away (no exact match)")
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
# Fixed design/manufacturing bounds (see allowed_d_nm in the injectivity
# check below) -- NOT derived from tidy_diams_nm. Deriving them from
# whichever samples this run happens to have loaded (N_SAMPLES may be a
# subset) would make t_of_d/r_of_d's clipping range -- and the t(d)/r(d)
# solver cache -- depend on subset composition instead of the actual design,
# and would silently narrow the clip range if a subset ever missed an
# extreme value. Instead, assert the data never exceeds the known range.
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
#     ridge vs Linear gap in Figure 2 suggests it does).

if RUN_DESIGN_QUALITY_CHECK:
    stage("Checking sampling-design quality (i.i.d. random vs space-filling)...")

    step_nm = (d_max - d_min) / (N_T_GRID - 1)
    level_idx = np.clip(np.round((tidy_diams_nm - d_min) / step_nm).astype(int), 0, N_T_GRID - 1)

    def pairwise_chi2(idx, n_levels):
        """idx: (n, p) integer level indices in [0, n_levels). For every axis
        pair, builds the n_levels x n_levels joint-occupancy table and scores
        its deviation from uniform via chi-square. Returns the mean over all
        p*(p-1)/2 pairs. Lower = more evenly/jointly covered (LHS/Sobol-like);
        higher = more clumped in some axis pair than chance would produce."""
        n, p = idx.shape
        expected = n / (n_levels ** 2)
        chi2s = []
        for a in range(p):
            for b in range(a + 1, p):
                counts = np.zeros((n_levels, n_levels))
                np.add.at(counts, (idx[:, a], idx[:, b]), 1)
                chi2s.append(np.sum((counts - expected) ** 2) / expected)
        return float(np.mean(chi2s))

    real_chi2 = pairwise_chi2(level_idx, N_T_GRID)

    n_null = 200
    null_chi2s = []
    rng_null = np.random.default_rng(7)
    for _ in range(n_null):
        idx_r = rng_null.integers(0, N_T_GRID, size=level_idx.shape)
        null_chi2s.append(pairwise_chi2(idx_r, N_T_GRID))
    null_chi2s = np.array(null_chi2s)
    chi2_pctile = float((null_chi2s < real_chi2).mean() * 100)

    log(f"Design check: mean pairwise level-occupancy chi-square = {real_chi2:.2f} "
        f"(i.i.d.-random reference over the SAME {N_T_GRID}-level marginal: "
        f"mean {null_chi2s.mean():.2f}, range [{null_chi2s.min():.2f}, {null_chi2s.max():.2f}] "
        f"over {n_null} synthetic draws)")
    log(f"  -> real design sits at the {chi2_pctile:.0f}th percentile "
        f"(lower = more evenly covered pairwise, i.e. Sobol/LHS-like; "
        f"~50th = indistinguishable from i.i.d. over these {N_T_GRID} discrete levels).")
    if chi2_pctile > 15:
        log("  VERDICT: existing design's pairwise level coverage statistically resembles PLAIN I.I.D. RANDOM sampling.")
    else:
        log("  VERDICT: existing design already shows pairwise stratification structure beyond i.i.d.")

    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    ax.hist(null_chi2s, bins=20, alpha=0.6, label=f"i.i.d. random over {N_T_GRID} levels ({n_null} draws)")
    ax.axvline(real_chi2, color="crimson", lw=2, label="actual training design")
    ax.set_xlabel("mean pairwise level-occupancy chi-square")
    ax.set_ylabel("count"); ax.set_title("Lower = more evenly covered pairwise (LHS/Sobol-like)")
    ax.legend()
    fig.suptitle(f"Figure 6 — is the existing {n_diam}-sample design already space-filling, "
                 f"given it's quantized to {N_T_GRID} levels/axis?")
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


# 6b. NULL TEST — SCALED-PCA VARIANT (diagnostic only; does not replace section 6)
# Hypothesis: pca_fit is fit on the raw concatenated [up | down] matrix, so if
# the down monitor's absolute field magnitude is much smaller than the up
# monitor's (e.g. reflection << transmission), the "COMBINED variance"
# threshold allocates most components to whichever monitor is larger in raw
# amplitude, starving the other of basis capacity regardless of feature or
# regression quality. lpa_ceil_up/lpa_ceil_dn above only DIAGNOSE this; they
# don't correct it. Here each monitor block is rescaled by its own train-set
# RMS magnitude before the PCA fit, so both monitors contribute comparably to
# the variance-threshold decision, then unscaled immediately after
# reconstruction so every metric below stays in the same physical units as
# section 6 and is directly comparable to it.
log("\n=== NULL TEST (SCALED-PCA VARIANT): per-monitor normalization before PCA ===")

up_scale = lpa_matrix[train_idx][:, :up_size].std()
dn_scale = lpa_matrix[train_idx][:, up_size:].std()
log(f"up_scale = {up_scale:.4g}, dn_scale = {dn_scale:.4g} (ratio {up_scale/dn_scale:.3g})")

lpa_matrix_scaled = np.hstack([
    lpa_matrix[:, :up_size] / up_scale,
    lpa_matrix[:, up_size:] / dn_scale,
])


def unscale_monitors(block):
    out = np.empty_like(block)
    out[:, :up_size] = block[:, :up_size] * up_scale
    out[:, up_size:] = block[:, up_size:] * dn_scale
    return out


lpa_mean_s, lpa_comps_s, lpa_ncomp_s = pca_fit(lpa_matrix_scaled[train_idx])
C_lpa_train_s = pca_project(lpa_matrix_scaled[train_idx], lpa_mean_s, lpa_comps_s)
C_lpa_val_s = pca_project(lpa_matrix_scaled[val_idx], lpa_mean_s, lpa_comps_s)

W_null_s = linear_fit(U_train, C_lpa_train_s)
lpa_recon_val_s = unscale_monitors(pca_reconstruct(linear_predict(W_null_s, U_val), lpa_mean_s, lpa_comps_s))
null_err_s = field_level_error(lpa_recon_val_s, lpa_matrix[val_idx], lpa_mean)
null_up_s, null_dn_s = per_monitor_error(lpa_recon_val_s, lpa_matrix[val_idx], lpa_mean)

lpa_ceil_recon_s = unscale_monitors(pca_reconstruct(C_lpa_val_s, lpa_mean_s, lpa_comps_s))
lpa_ceiling_s = field_level_error(lpa_ceil_recon_s, lpa_matrix[val_idx], lpa_mean)
lpa_ceil_up_s, lpa_ceil_dn_s = per_monitor_error(lpa_ceil_recon_s, lpa_matrix[val_idx], lpa_mean)

log(f"LPA PCA components (scaled, {variance_threshold*100:.1f}% of per-monitor-normalized variance): "
    f"{lpa_ncomp_s}  (baseline was {lpa_ncomp})")
log(f"Null-test val error (scaled): {100*null_err_s.mean():.3f}%  [combined]  "
    f"(baseline {100*null_err.mean():.3f}%)")
log(f"  up monitor:   {100*null_up_s.mean():.3f}%  (basis floor {100*lpa_ceil_up_s.mean():.3f}%)   "
    f"[baseline: {100*null_up.mean():.3f}% / floor {100*lpa_ceil_up.mean():.3f}%]")
log(f"  down monitor: {100*null_dn_s.mean():.3f}%  (basis floor {100*lpa_ceil_dn_s.mean():.3f}%)   "
    f"[baseline: {100*null_dn.mean():.3f}% / floor {100*lpa_ceil_dn.mean():.3f}%]")

if lpa_ceil_dn_s.mean() < lpa_ceil_dn.mean():
    log(f"  -> per-monitor scaling narrows the down-monitor basis floor by "
        f"{100*(lpa_ceil_dn.mean() - lpa_ceil_dn_s.mean()):.2f} pts. Confirms the hypothesis -- "
        "port the scaled-PCA approach into WORKING___comparison_512_ridge.py.")
else:
    log("  -> scaling did NOT improve the down-monitor basis floor; the gap is not "
        "primarily a PCA-allocation artifact. Do not port this change.")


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
        f_up = np.stack([field_op(reference_fields_up[i], op, x_coords_up, y_coords_up) for i in check_ids])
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


# 7b. Augmentation consistency check — SCALED-PCA VARIANT (uses 6b's null model)
# Same check as section 7, but predicting via the scaled-PCA null model
# (W_null_s / lpa_mean_s / lpa_comps_s from 6b) instead of the baseline one, to
# see whether the scaled variant holds up as well as the baseline on this
# independent check. Purely diagnostic: it does NOT touch USE_AUGMENTATION --
# that gate belongs to section 7 alone, since it validates the diam_perm <->
# field_op symmetry mapping itself, a property independent of which null
# model is used to predict. Runs against the same check_ids as section 7.
if USE_AUGMENTATION:
    log("\n=== AUGMENTATION CONSISTENCY CHECK (scaled-PCA variant, up-monitor slice only) ===")
    worst_s = 0.0
    for op in AUG_OPS[1:]:
        p = diam_perm(op)
        d_t = tidy_diams_nm[check_ids][:, p]
        U_t = (u_features(d_t) - u_mean) / u_std
        pred_s = unscale_monitors(pca_reconstruct(linear_predict(W_null_s, U_t), lpa_mean_s, lpa_comps_s))
        f_up = np.stack([field_op(reference_fields_up[i], op, x_coords_up, y_coords_up) for i in check_ids])
        pred_up_s = pred_s[:, :up_size]
        truth_up = f_up.reshape(len(check_ids), -1)
        mean_up = lpa_mean[:, :up_size]
        err_s = np.linalg.norm(pred_up_s - truth_up, axis=1) / np.linalg.norm(truth_up - mean_up, axis=1)
        log(f"  op '{op}': mean rel error = {100*err_s.mean():.2f}%")
        worst_s = max(worst_s, err_s.mean())
    if worst_s > AUG_VERIFY_TOL:
        log(f"Augmentation check (scaled variant) FAILED (worst {100*worst_s:.1f}% > {100*AUG_VERIFY_TOL:.0f}%).")
    else:
        log("Augmentation check (scaled variant) passed (up-monitor slice).")


# 8. Residual PCA (basis from ORIGINAL training samples, matching v1)
log("\n=== RESIDUAL PCA ===")
res_mean, res_comps, res_ncomp = pca_fit(residual_matrix[train_idx])
log(f"Residual PCA components ({variance_threshold*100:.1f}%): {res_ncomp}")

C_res_val = pca_project(residual_matrix[val_idx], res_mean, res_comps)
ceiling = field_level_error(
    pca_reconstruct(C_res_val, res_mean, res_comps), residual_matrix[val_idx], res_mean
)
log(f"Known-coefficient ceiling (best any surrogate can do): {100*ceiling.mean():.2f}%")

# 8a. Per-monitor breakdown of the residual ceiling (diagnostic only).
# `res_comps` is one PCA basis fit on the CONCATENATED [up | down] residual
# block, exactly like `lpa_comps` in section 6 -- and section 6 showed that
# basis quietly starved the down monitor of components because the up
# monitor's absolute field magnitude is ~5x larger (see up_scale/dn_scale in
# 6b), so a "COMBINED variance" threshold allocates it most of the modes.
# The 5.16%-style combined `ceiling` above can hide the same split here: a
# surrogate could look fine on the combined metric while being unable to
# represent the down monitor at all. This checks that directly instead of
# assuming the residual block doesn't have the same imbalance.
res_ceil_up, res_ceil_dn = per_monitor_error(
    pca_reconstruct(C_res_val, res_mean, res_comps), residual_matrix[val_idx], res_mean)
log(f"  up monitor:   {100*res_ceil_up.mean():.2f}%")
log(f"  down monitor: {100*res_ceil_dn.mean():.2f}%")

# 8a-scaled. Same per-monitor-normalization fix as 6b, applied to the
# residual basis. Purely diagnostic -- does not change res_comps/C_train
# used downstream. Each monitor block is rescaled by its own train-set RMS
# magnitude before the PCA fit (so both contribute comparably to which modes
# get kept), then unscaled immediately after reconstruction so the ceiling
# stays in the same physical units as `ceiling`/res_ceil_up/res_ceil_dn above.
res_up_scale = residual_matrix[train_idx][:, :up_size].std()
res_dn_scale = residual_matrix[train_idx][:, up_size:].std()
log(f"  residual up_scale = {res_up_scale:.4g}, dn_scale = {res_dn_scale:.4g} "
    f"(ratio {res_up_scale/res_dn_scale:.3g})")

residual_matrix_scaled = np.hstack([
    residual_matrix[:, :up_size] / res_up_scale,
    residual_matrix[:, up_size:] / res_dn_scale,
])


def unscale_residual_monitors(block):
    out = np.empty_like(block)
    out[:, :up_size] = block[:, :up_size] * res_up_scale
    out[:, up_size:] = block[:, up_size:] * res_dn_scale
    return out


res_mean_s, res_comps_s, res_ncomp_s = pca_fit(residual_matrix_scaled[train_idx])
C_res_val_s = pca_project(residual_matrix_scaled[val_idx], res_mean_s, res_comps_s)
res_recon_val_s = unscale_residual_monitors(pca_reconstruct(C_res_val_s, res_mean_s, res_comps_s))
ceiling_s = field_level_error(res_recon_val_s, residual_matrix[val_idx], res_mean)
res_ceil_up_s, res_ceil_dn_s = per_monitor_error(res_recon_val_s, residual_matrix[val_idx], res_mean)
log(f"Residual PCA components (scaled): {res_ncomp_s}  (baseline was {res_ncomp})")
log(f"Known-coefficient ceiling (scaled): {100*ceiling_s.mean():.2f}%  (baseline {100*ceiling.mean():.2f}%)")
log(f"  up monitor:   {100*res_ceil_up_s.mean():.2f}%  [baseline: {100*res_ceil_up.mean():.2f}%]")
log(f"  down monitor: {100*res_ceil_dn_s.mean():.2f}%  [baseline: {100*res_ceil_dn.mean():.2f}%]")

# A real fix (like the LPA basis in section 6, a 37.5-pt swing) should show a
# clear net win: the down-monitor gain should be both non-trivial in absolute
# terms and bigger than whatever it costs the up monitor. A same-direction but
# tiny move (as small as noise) is not that -- checking sign alone overstates
# it, so require a minimum improvement AND that the up monitor isn't paying
# more than the down monitor gains.
MEANINGFUL_IMPROVEMENT_PTS = 1.0
dn_gain = 100 * (res_ceil_dn.mean() - res_ceil_dn_s.mean())
up_cost = 100 * (res_ceil_up_s.mean() - res_ceil_up.mean())
if dn_gain > MEANINGFUL_IMPROVEMENT_PTS and dn_gain > up_cost:
    log(f"  -> per-monitor scaling narrows the down-monitor residual floor by "
        f"{dn_gain:.2f} pts (up monitor cost: {up_cost:+.2f} pts). Same imbalance as the LPA "
        "basis in section 6 -- consider fitting res_comps on the scaled residual matrix instead.")
else:
    log(f"  -> scaling did not meaningfully improve the down-monitor residual floor "
        f"(gain {dn_gain:+.2f} pts, up-monitor cost {up_cost:+.2f} pts). Unlike the LPA basis, "
        "this does not look like a scale-allocation artifact -- likely genuine down-monitor "
        "complexity. Do not port the scaled-PCA fix here.")

# 8b. Residual-basis ceiling under augmentation (diagnostic only).
# `res_comps` above was fit ONLY on the unflipped train_idx residuals, but
# section 8 below is about to feed the mx/my/c2-flipped copies of those same
# rows through that SAME basis to build C_train (the surrogate's regression
# target). A PCA basis is only guaranteed to compactly represent the data it
# was fit on -- there's no guarantee that a mirrored/rotated residual field
# also lands near that subspace, so this checks it directly instead of
# assuming it. The `ceiling` above can't tell us this: it's computed on
# val_idx, which is never augmented.
# This mirrors the lpa_ceil_up/lpa_ceil_dn check in section 6, but for the
# residual basis and the augmented copies instead of the LPA basis and the
# validation set. If these per-op numbers are close to `ceiling` above,
# augmentation is basis-safe. If they're much worse, C_train for the flipped
# rows is a lossy target before the surrogate even sees it, and res_comps
# would need to be refit on the augmented set to fix it (at the cost of no
# longer matching v1's basis exactly).
if USE_AUGMENTATION:
    log("\n=== RESIDUAL PCA CEILING UNDER AUGMENTATION (per-op, diagnostic) ===")
    for op in AUG_OPS[1:]:
        truth_up_op = np.stack([field_op(residual_fields_up[i], op, x_coords_up, y_coords_up) for i in train_idx])
        truth_dn_op = np.stack([field_op(residual_fields_down[i], op, x_coords_down, y_coords_down) for i in train_idx])
        truth_op = flatten_pair(truth_up_op, truth_dn_op)
        C_true_op = pca_project(truth_op, res_mean, res_comps)
        recon_op = pca_reconstruct(C_true_op, res_mean, res_comps)
        err_op = field_level_error(recon_op, truth_op, res_mean)
        log(f"  op '{op}': residual-basis ceiling on flipped train copies = {100*err_op.mean():.2f}%  "
            f"(unaugmented val ceiling: {100*ceiling.mean():.2f}%)")

# 8c. Independent per-monitor residual PCA (diagnostic only; does not
# change res_comps/C_train used downstream). Section 8a asks "how well does
# the SHARED [up|down] basis reconstruct each monitor"; this asks a
# different question -- how many components does EACH monitor need on its
# OWN, independently-fit basis to hit the same variance_threshold, and what
# ceiling does that independent basis reach. Compares the combined res_ncomp/
# ceiling from section 8 against up-only + down-only fit separately, so you
# can see whether combining both monitors into one PCA saves total
# components (shared structure) or costs components/error versus just
# fitting each monitor on its own.
def residual_pca_solo(label, matrix_slice):
    mean, comps, ncomp = pca_fit(matrix_slice[train_idx])
    C_val = pca_project(matrix_slice[val_idx], mean, comps)
    err = field_level_error(pca_reconstruct(C_val, mean, comps), matrix_slice[val_idx], mean)
    log(f"  {label}-only PCA components ({variance_threshold*100:.1f}%): {ncomp}  "
        f"ceiling: {100*err.mean():.2f}%")
    return ncomp, err


log("\n=== RESIDUAL PCA, UP-ONLY AND DOWN-ONLY BASES (diagnostic) ===")
up_ncomp, up_err = residual_pca_solo("up", residual_matrix[:, :up_size])
dn_ncomp, dn_err = residual_pca_solo("down", residual_matrix[:, up_size:])
log(f"  combined [up|down] basis: {res_ncomp} components, ceiling {100*ceiling.mean():.2f}%  "
    f"(up-only: {up_ncomp} @ {100*up_err.mean():.2f}%, down-only: {dn_ncomp} @ {100*dn_err.mean():.2f}%, "
    f"separate total {up_ncomp + dn_ncomp})")
if res_ncomp < up_ncomp + dn_ncomp:
    log(f"  -> combined basis uses FEWER components ({res_ncomp}) than separate bases would need "
        f"({up_ncomp + dn_ncomp} total) -- up/down share structure worth keeping combined.")
elif res_ncomp > up_ncomp + dn_ncomp:
    log(f"  -> combined basis uses MORE components ({res_ncomp}) than separate bases would need "
        f"({up_ncomp + dn_ncomp} total) -- combining is costing capacity; consider separate bases.")
else:
    log("  -> combined basis uses exactly as many components as the two separate bases summed.")

# Build the (possibly augmented) training set of (diameters, residual field).
if USE_AUGMENTATION:
    aug_d, aug_up, aug_dn = [], [], []
    for op in AUG_OPS:
        p = diam_perm(op)
        aug_d.append(tidy_diams_nm[train_idx][:, p])
        aug_up.append(np.stack([field_op(residual_fields_up[i], op, x_coords_up, y_coords_up) for i in train_idx]))
        aug_dn.append(np.stack([field_op(residual_fields_down[i], op, x_coords_down, y_coords_down) for i in train_idx]))
    d_train_nm = np.vstack(aug_d)
    residual_train_matrix = flatten_pair(np.vstack(aug_up), np.vstack(aug_dn))
    log(f"Augmented training set: {len(train_idx)} -> {d_train_nm.shape[0]} samples (x{len(AUG_OPS)})")
else:
    d_train_nm = tidy_diams_nm[train_idx]
    residual_train_matrix = residual_matrix[train_idx]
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


# 9. Shape check: array shapes feeding the u-feature standardization step
log(f"\n[shape check] d_train_nm: {d_train_nm.shape} "
    f"Uu_train_raw: {Uu_train_raw.shape} "
    f"Xu_train: {Xu_train.shape} Xu_val: {Xu_val.shape}")

near_extreme = np.isclose(tidy_diams_nm, 70, atol=0.5) | np.isclose(tidy_diams_nm, 170, atol=0.5)
log(f"fraction of samples with >=1 extreme pillar: {near_extreme.any(axis=1).mean():.3f}")
log(f"mean extreme pillars per sample: {near_extreme.sum(axis=1).mean():.2f}")


# 10. Injectivity check: are the 11 allowed diameters (70-170nm, 10nm steps)
# far enough apart in (t, r) space to be distinguishable,
# or do two non-adjacent diameters land close together?
# Reuses t_of_d/r_of_d from section 3 instead of re-loading T_CACHE_FILE.
log("\n=== INJECTIVITY CHECK: t(d), r(d) separation across allowed diameters ===")
allowed_d_nm = np.arange(70, 171, 10)  # the 11 manufacturable diameters
t_vals = t_of_d(allowed_d_nm)
r_vals = r_of_d(allowed_d_nm)

# same representation u_features() uses: [t.re, t.im, r.re, r.im] per diameter
feats = np.stack([t_vals.real, t_vals.imag, r_vals.real, r_vals.imag], axis=1)

rows = sorted(
    (np.linalg.norm(feats[i] - feats[j]), int(allowed_d_nm[i]), int(allowed_d_nm[j]))
    for i, j in combinations(range(11), 2)
)

log("5 closest diameter pairs (dist, d_i, d_j):")
for dist, di, dj in rows[:5]:
    log(f"  {dist:8.4f}   {di:4d} nm  &  {dj:4d} nm")

adjacent_min = min(d for d, di, dj in rows if dj - di == 10)
log(f"Smallest distance overall:        {rows[0][0]:.4f}  ({rows[0][1]}&{rows[0][2]} nm)")
log(f"Smallest among ADJACENT diameters: {adjacent_min:.4f}")
log("If the overall smallest pair isn't also an adjacent pair, or is much "
    "smaller than the adjacent minimum, two non-adjacent diameters are "
    "landing close together in (t,r) -- real ambiguity in the features.")


# 11a. Coupling/asymmetry check
# Step 1 from the CDA proposal: does diameter-asymmetry -- how much a
# pillar's actual neighbors differ from itself -- correlate with the size
# of the real Tidy3D-LPA residual? Split by monitor rather than using residual_matrix's combined norm.
log("\n=== COUPLING/ASYMMETRY CHECK (diagnostic) ===")

def _neighbor_pairs_wrapped():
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


NEIGHBOR_PAIRS_WRAPPED = _neighbor_pairs_wrapped()


def asymmetry_score(diams_nm_matrix, pairs=NEIGHBOR_PAIRS_WRAPPED):
    score = np.zeros(diams_nm_matrix.shape[0])
    for k1, k2 in pairs:
        score += np.abs(diams_nm_matrix[:, k1] - diams_nm_matrix[:, k2])
    return score


asym = asymmetry_score(tidy_diams_nm[train_idx])
resid_combined = np.linalg.norm(residual_matrix[train_idx], axis=1)
resid_up = np.linalg.norm(residual_matrix[train_idx][:, :up_size], axis=1)
resid_dn = np.linalg.norm(residual_matrix[train_idx][:, up_size:], axis=1)

for label, resid in [("combined", resid_combined), ("up", resid_up), ("down", resid_dn)]:
    r_pearson = np.corrcoef(asym, resid)[0, 1]
    rho, pval = spearmanr(asym, resid)
    log(f"  {label:>8}: Pearson r = {r_pearson:+.3f}   Spearman rho = {rho:+.3f}  (p = {pval:.2e})")

fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
for ax, label, resid in zip(axes, ["combined", "up", "down"], [resid_combined, resid_up, resid_dn]):
    ax.scatter(asym, resid, s=6, alpha=0.3, edgecolors="none")
    ax.set_xlabel("diameter-asymmetry score (nm)")
    ax.set_ylabel(f"||residual|| ({label})")
    ax.set_title(label)
fig.suptitle("Figure 7 — diameter-asymmetry vs. residual magnitude, per monitor")
savefig(fig, "fig7_asymmetry_vs_residual.png")
plt.show()


# 11b. Coupling/asymmetry check, RELATIVE residual variant (diagnostic).
# 11a used raw ||residual||, which conflates "how big is the coupling
# mismatch" with "how bright is this sample overall" -- the same kind of
# magnitude confound sections 6b/8a-scaled already corrected for on the
# PCA side. Two things below: (1) a direct test of whether that confound
# is actually present, (2) the fix -- normalize by ||LPA field|| per
# sample, same spirit as field_level_error, to isolate the FRACTIONAL
# mismatch from each sample's raw brightness.
log("\n=== COUPLING/ASYMMETRY CHECK, RELATIVE RESIDUAL VARIANT (diagnostic) ===")

lpa_norm_up = np.linalg.norm(reference_fields_up[train_idx].reshape(len(train_idx), -1), axis=1)
lpa_norm_dn = np.linalg.norm(reference_fields_down[train_idx].reshape(len(train_idx), -1), axis=1)

for label, lpa_norm in [("up", lpa_norm_up), ("down", lpa_norm_dn)]:
    r_pearson = np.corrcoef(asym, lpa_norm)[0, 1]
    log(f"  asymmetry vs ||LPA field|| ({label}): Pearson r = {r_pearson:+.3f}  "
        f"(negative => more asymmetric samples are dimmer here, which alone "
        f"would explain a raw-residual sign flip)")

rel_resid_up = resid_up / lpa_norm_up
rel_resid_dn = resid_dn / lpa_norm_dn

for label, resid in [("up (relative)", rel_resid_up), ("down (relative)", rel_resid_dn)]:
    r_pearson = np.corrcoef(asym, resid)[0, 1]
    rho, pval = spearmanr(asym, resid)
    log(f"  {label:>16}: Pearson r = {r_pearson:+.3f}   Spearman rho = {rho:+.3f}  (p = {pval:.2e})")

# 11c. Coupling/asymmetry check, RESONANT proxy (diagnostic).
# 11b's up-relative null could mean no coupling signal, or could mean the
# raw-diameter proxy is the wrong yardstick -- t(d)/r(d) are strongly
# resonant and nonlinear (section 3's phase-winding numbers), so
# |d_i - d_j| can miss real mismatch that |t(d_i)-t(d_j)| or |r(d_i)-r(d_j)|
# would catch. Reuses the already-computed relative residuals from 11b.
# Each monitor tested against ITS OWN driving response, per u_features()'s
# own docstring ("t drives the up-monitor LPA field, r drives the
# down-monitor"): up against a t-based proxy, down against an r-based one.

log("\n=== COUPLING/ASYMMETRY CHECK, RESONANT PROXY (diagnostic) ===")


def t_asymmetry_score(diams_nm_matrix, pairs=NEIGHBOR_PAIRS_WRAPPED):
    t = t_of_d(diams_nm_matrix)
    score = np.zeros(diams_nm_matrix.shape[0])
    for k1, k2 in pairs:
        score += np.abs(t[:, k1] - t[:, k2])
    return score


def r_asymmetry_score(diams_nm_matrix, pairs=NEIGHBOR_PAIRS_WRAPPED):
    r = r_of_d(diams_nm_matrix)
    score = np.zeros(diams_nm_matrix.shape[0])
    for k1, k2 in pairs:
        score += np.abs(r[:, k1] - r[:, k2])
    return score


t_asym = t_asymmetry_score(tidy_diams_nm[train_idx])
r_asym = r_asymmetry_score(tidy_diams_nm[train_idx])

for label, proxy, resid in [
    ("up (relative)", t_asym, rel_resid_up),
    ("down (relative)", r_asym, rel_resid_dn),
]:
    r_pearson = np.corrcoef(proxy, resid)[0, 1]
    rho, pval = spearmanr(proxy, resid)
    log(f"  {label:>16}: Pearson r = {r_pearson:+.3f}   Spearman rho = {rho:+.3f}  (p = {pval:.2e})")

# 12. Write summary
with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write("\n".join(summary_lines) + "\n")
print(f"\nAll outputs in ./{OUT_DIR}/ — summary.txt has the full log.")

