import os
import zipfile
import glob
import numpy as np
import tidy3d as td
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import pdist, squareform

# ============================================================
# Steps 1-12 of Compare_MLP.py, stripped of all plotting, to
# reproduce C_train / d_train exactly, then check smoothness of
# the diameter -> coefficient map directly (no surrogate involved).
# ============================================================

ZIP_FILENAME = "batch_sweep_3x3matrix.zip"
CACHE_DIR = "batch_sweep_cache_3x3_matrix"

wl = 0.49355
k_sub = (2 * np.pi * 1.4759) / wl
z_source_to_interface = 0.20

if os.path.exists(ZIP_FILENAME) and not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_FILENAME, 'r') as zip_ref:
        zip_ref.extractall(CACHE_DIR)

all_files = glob.glob(os.path.join(CACHE_DIR, "*.hdf5"))
hdf5_files = [f for f in all_files if not f.endswith("batch.hdf5")]

tidy_data = []
for file_path in hdf5_files:
    sim_data = td.SimulationData.from_file(file_path)
    pillar_diams_nm = np.array([
        s.geometry.radius * 2 * 1000 for s in sim_data.simulation.structures[1:10]
    ])
    ex_complex_up = sim_data["field_up"].Ex.values[:, :, 0, 0]
    ex_complex_down = sim_data["field_down"].Ex.values[:, :, 0, 0]
    up_correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    down_correction = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    field_deembedded_up = ex_complex_up * up_correction
    field_deembedded_down = ex_complex_down * down_correction
    tidy_data.append((pillar_diams_nm, field_deembedded_up, field_deembedded_down))

tidy_data.sort(key=lambda x: x[0].mean())
tidy_diams_nm = np.stack([x[0] for x in tidy_data])
tidy_fields_up = np.stack([x[1] for x in tidy_data])
tidy_fields_down = np.stack([x[2] for x in tidy_data])

x_coords_up = sim_data["field_up"].Ex.coords['x'].values
y_coords_up = sim_data["field_up"].Ex.coords['y'].values
x_coords_down = sim_data["field_down"].Ex.coords['x'].values
y_coords_down = sim_data["field_down"].Ex.coords['y'].values

LPA_FILENAME = "LPA_3x3_predicted_fields.npz"
lpa_data = np.load(LPA_FILENAME)
lpa_diams_nm = lpa_data["diameters_nm"]
lpa_field_up = lpa_data["field_up"]
lpa_field_down = lpa_data["field_down"]
lpa_x_um = lpa_data["x_nm"] / 1000.0
lpa_y_um = lpa_data["y_nm"] / 1000.0


def regrid_complex_to(field, x_src, y_src, x_dst, y_dst):
    interp_re = RegularGridInterpolator((x_src, y_src), np.real(field), bounds_error=False, fill_value=0.0)
    interp_im = RegularGridInterpolator((x_src, y_src), np.imag(field), bounds_error=False, fill_value=0.0)
    Xd, Yd = np.meshgrid(x_dst, y_dst, indexing="ij")
    pts = np.stack([Xd.ravel(), Yd.ravel()], axis=-1)
    return (interp_re(pts) + 1j * interp_im(pts)).reshape(Xd.shape)


def match_lpa_sample(diam_nm, tol_nm=1.0):
    dists = np.linalg.norm(lpa_diams_nm - diam_nm[None, :], axis=1)
    best = int(np.argmin(dists))
    if dists[best] > tol_nm:
        print(f"WARNING: nearest LPA sample is {dists[best]:.3f}nm away")
    return best


n_diam = tidy_fields_up.shape[0]
reference_fields_up = np.empty_like(tidy_fields_up)
reference_fields_down = np.empty_like(tidy_fields_down)

for i in range(n_diam):
    lpa_idx = match_lpa_sample(tidy_diams_nm[i])
    reference_fields_up[i] = regrid_complex_to(lpa_field_up[lpa_idx], lpa_x_um, lpa_y_um, x_coords_up, y_coords_up)
    reference_fields_down[i] = regrid_complex_to(lpa_field_down[lpa_idx], lpa_x_um, lpa_y_um, x_coords_down, y_coords_down)


def fit_global_scale(reference, target):
    ref_flat = reference.reshape(reference.shape[0], -1)
    tgt_flat = target.reshape(target.shape[0], -1)
    return np.vdot(ref_flat, tgt_flat) / np.vdot(ref_flat, ref_flat)

alpha_up = fit_global_scale(reference_fields_up, tidy_fields_up)
alpha_down = fit_global_scale(reference_fields_down, tidy_fields_down)
reference_fields_up = reference_fields_up * alpha_up
reference_fields_down = reference_fields_down * alpha_down


def crop_to_bounds(x, y, field):
    x_mask = (x >= lpa_x_um.min()) & (x <= lpa_x_um.max())
    y_mask = (y >= lpa_y_um.min()) & (y <= lpa_y_um.max())
    return x[x_mask], y[y_mask], field[:, x_mask][:, :, y_mask]

_, _, tidy_fields_up = crop_to_bounds(x_coords_up, y_coords_up, tidy_fields_up)
x_coords_up, y_coords_up, reference_fields_up = crop_to_bounds(x_coords_up, y_coords_up, reference_fields_up)
_, _, tidy_fields_down = crop_to_bounds(x_coords_down, y_coords_down, tidy_fields_down)
x_coords_down, y_coords_down, reference_fields_down = crop_to_bounds(x_coords_down, y_coords_down, reference_fields_down)
residual_fields_up = tidy_fields_up - reference_fields_up
residual_fields_down = tidy_fields_down - reference_fields_down

up_flat = residual_fields_up.reshape(n_diam, -1)
down_flat = residual_fields_down.reshape(n_diam, -1)
field_matrix = np.hstack([up_flat, down_flat])

TRAIN_FRACTION = 0.8
rng = np.random.default_rng(0)
shuffled_idx = rng.permutation(n_diam)
n_train = max(1, round(n_diam * TRAIN_FRACTION))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])

field_matrix_train = field_matrix[train_idx]
variance_threshold = 0.995
train_mean = field_matrix_train.mean(axis=0, keepdims=True)
centered = field_matrix_train - train_mean
U, S, Vh = np.linalg.svd(centered, full_matrices=False)
S = S / np.sqrt(len(train_idx) - 1)
explained_variance_ratio = S ** 2 / np.sum(S ** 2)
cumulative_variance = np.cumsum(explained_variance_ratio)
relevant_comps = np.argmax(cumulative_variance >= variance_threshold) + 1
components = Vh[:relevant_comps]

C_train = centered @ components.conj().T   # (n_train, relevant_comps), complex
d_train_nm = tidy_diams_nm[train_idx]       # (n_train, 9)
d_val_nm = tidy_diams_nm[val_idx]
d_mean = d_train_nm.mean(axis=0, keepdims=True)
d_std = d_train_nm.std(axis=0, keepdims=True)
d_train = (d_train_nm - d_mean) / d_std
d_val = (d_val_nm - d_mean) / d_std

print(f"n_train={len(train_idx)}, relevant_comps={relevant_comps}")

# ============================================================
# Smoothness diagnostic: for every pair of TRAINING samples, is
# "close in diameter space" associated with "close in coefficient
# space"? If the true map is smooth, small diameter distance should
# imply small coefficient distance. A scattered/uncorrelated or
# discontinuous relationship (small diam distance, large coeff
# distance for some pairs) would explain why no smooth-function
# surrogate (linear/RBF/MLP) can fit it.
# ============================================================
diam_dist = squareform(pdist(d_train_nm))                      # (n_train, n_train), nm
C_train_real = np.hstack([C_train.real, C_train.imag])         # stack for real-valued distance
coeff_dist = squareform(pdist(C_train_real))                   # (n_train, n_train)

iu = np.triu_indices(len(train_idx), k=1)
dd = diam_dist[iu]
cd = coeff_dist[iu]

corr = np.corrcoef(dd, cd)[0, 1]
print(f"\nPearson correlation between pairwise diameter-distance and "
      f"pairwise coefficient-distance (all {len(dd)} training pairs): {corr:.4f}")
print("(near 1.0 = smooth map; near 0 = no relationship; "
      "a cloud of points with some very-close-diam/very-far-coeff outliers = discontinuity)")

# Focus on the closest 5% of diameter-pairs: if the map is smooth,
# these should also be the closest coefficient-pairs. If instead some
# of these pairs have coefficient distances comparable to the FULL
# population's typical distance, that's a discontinuity/jump.
n_pairs = len(dd)
k_close = max(1, n_pairs // 20)
close_order = np.argsort(dd)[:k_close]
cd_close = cd[close_order]
dd_close = dd[close_order]

print(f"\nAmong the closest {k_close} diameter-pairs (5th percentile of pairwise diam distance):")
print(f"  diam distance range: {dd_close.min():.3f} - {dd_close.max():.3f} nm")
print(f"  coeff distance: mean={cd_close.mean():.4f}, median={np.median(cd_close):.4f}, "
      f"max={cd_close.max():.4f}")
print(f"  (for reference) coeff distance over ALL pairs: mean={cd.mean():.4f}, median={np.median(cd):.4f}")

frac_close_diam_far_coeff = np.mean(cd_close > np.median(cd))
print(f"  fraction of these close-in-diameter pairs whose coeff distance is still "
      f">= the population median coeff distance: {frac_close_diam_far_coeff:.2%}")
print("  (if this is high, near-identical diameters are producing wildly different "
      "residual-field coefficients -- a genuine discontinuity, not a smooth-but-hard-to-fit map)")

# Worst offenders: closest-in-diameter pairs with largest coeff jump
worst = close_order[np.argsort(-cd_close)[:10]]
print(f"\nTop 10 worst 'close diameters, large coefficient jump' pairs (sample indices are into d_train_nm/C_train):")
for w in worst:
    i, j = iu[0][w], iu[1][w]
    print(f"  train_idx pair ({i:3d},{j:3d}): diam_dist={diam_dist[i,j]:8.3f} nm   "
          f"coeff_dist={coeff_dist[i,j]:8.4f}   "
          f"(diam_i={np.round(d_train_nm[i],1)}, diam_j={np.round(d_train_nm[j],1)})")

# Also: per-mode check on the dominant coefficient (largest singular value
# mode) against the SUM diameter (single scalar proxy), sorted, to visualize
# jaggedness directly in text form.
mode0 = C_train[:, 0]
sum_diam = d_train_nm.sum(axis=1)
order = np.argsort(sum_diam)

# ============================================================
# Does the worst close-diam/large-coeff-jump behavior cluster near the
# suspected resonance band (~125-137nm, per prior single-pillar dispersion
# finding), or is it spread across the whole diameter range?
# For each pair, look at which pillar(s) changed the most and whether
# either endpoint sits in the resonance band.
# ============================================================
RESONANCE_LO, RESONANCE_HI = 125.0, 137.0

def pair_summary(w):
    i, j = iu[0][w], iu[1][w]
    per_pillar_diff = np.abs(d_train_nm[i] - d_train_nm[j])
    dom_pillar = int(np.argmax(per_pillar_diff))
    in_res_i = np.any((d_train_nm[i] >= RESONANCE_LO) & (d_train_nm[i] <= RESONANCE_HI))
    in_res_j = np.any((d_train_nm[j] >= RESONANCE_LO) & (d_train_nm[j] <= RESONANCE_HI))
    # does the dominant-changing pillar itself cross through the band?
    lo_d, hi_d = sorted([d_train_nm[i, dom_pillar], d_train_nm[j, dom_pillar]])
    crosses_band = (lo_d <= RESONANCE_HI) and (hi_d >= RESONANCE_LO)
    return in_res_i or in_res_j, crosses_band, per_pillar_diff

# Baseline: over ALL close-diam pairs (not just top-10), what fraction touch
# the resonance band at all, vs. what fraction of the worst 10% (by coeff
# jump, within the close-diam set) touch it?
touches_band_close = np.array([pair_summary(w)[0] for w in close_order])
crosses_band_close = np.array([pair_summary(w)[1] for w in close_order])

# rank close pairs by coeff jump; compare top decile vs bottom decile
order_by_jump = np.argsort(-cd_close)
n_decile = max(1, len(cd_close) // 10)
top_decile = order_by_jump[:n_decile]
bottom_decile = order_by_jump[-n_decile:]

print(f"\nResonance-band ({RESONANCE_LO}-{RESONANCE_HI}nm) involvement, among close-diameter pairs:")
print(f"  Overall (all {len(close_order)} close pairs): "
      f"{touches_band_close.mean():.1%} touch band, {crosses_band_close.mean():.1%} dominant-pillar crosses band")
print(f"  Top decile by coeff jump ({n_decile} pairs): "
      f"{touches_band_close[top_decile].mean():.1%} touch band, "
      f"{crosses_band_close[top_decile].mean():.1%} dominant-pillar crosses band")
print(f"  Bottom decile by coeff jump ({n_decile} pairs, i.e. LEAST jumpy): "
      f"{touches_band_close[bottom_decile].mean():.1%} touch band, "
      f"{crosses_band_close[bottom_decile].mean():.1%} dominant-pillar crosses band")
print("  (if top decile >> bottom decile, the big jumps really are concentrated "
      "near the resonance band; if they're similar, the jumpiness is spread "
      "across the whole diameter range, not localized)")

print(f"\nDominant-mode coefficient (mode 0) vs. total diameter (sorted), first 30 of {len(order)}:")
print(f"{'sum_diam(nm)':>14} {'Re(C0)':>10} {'Im(C0)':>10} {'|C0|':>10}")
for idx in order[:30]:
    c = mode0[idx]
    print(f"{sum_diam[idx]:14.2f} {c.real:10.3f} {c.imag:10.3f} {abs(c):10.3f}")

# ============================================================
# Per-mode smoothness: is diameter proximity predictive of coefficient
# proximity SEPARATELY for each of the 21 PCA modes? If the dominant
# (largest-variance, most physically important) modes are smooth/learnable
# while only the trailing modes are chaotic, a surrogate that only predicts
# the top few modes (and accepts a fixed/mean value for the rest) could
# work far better than trying to predict all 21 jointly.
# ============================================================
print(f"\nPer-mode smoothness (Pearson r between pairwise diameter-distance "
      f"and pairwise |delta coefficient|, mode-by-mode):")
print(f"{'mode':>5} {'sing.val (S)':>13} {'var.frac':>9} {'corr(r)':>9}")
mode_corrs = []
for k in range(relevant_comps):
    ck = C_train[:, k]
    ck_dist = np.abs(ck[iu[0]] - ck[iu[1]])
    r = np.corrcoef(dd, ck_dist)[0, 1]
    mode_corrs.append(r)
    print(f"{k:5d} {S[k]:13.3f} {explained_variance_ratio[k]:9.4f} {r:9.4f}")

mode_corrs = np.array(mode_corrs)
print(f"\nMean |r| over modes 0-4 (dominant): {np.abs(mode_corrs[:5]).mean():.4f}")
print(f"Mean |r| over modes {relevant_comps-5}-{relevant_comps-1} (trailing): "
      f"{np.abs(mode_corrs[-5:]).mean():.4f}")
print("(if dominant modes have much higher |r| than trailing modes, a surrogate "
      "restricted to the top few modes should perform much better than the "
      "current all-21-modes-at-once approach)")

# ============================================================
# Nearest-neighbor "surrogate": for each validation sample, instead of a
# fitted global function d -> C, just use the ACTUAL coefficients of the
# k closest training samples (by diameter distance), averaged. No fitted
# function, no smoothness assumption beyond "local" behavior. Compare its
# field-reconstruction error to Linear/RBF/MLP's 89.39% / 86.65% / 93.60%.
# ============================================================
field_matrix_val = field_matrix[val_idx]
centered_val = field_matrix_val - train_mean
C_val = centered_val @ components.conj().T
d_val_nm = tidy_diams_nm[val_idx]
ref_norm = np.linalg.norm(centered_val, axis=1)

def reconstruct_from_coeffs(C_pred):
    return C_pred @ components + train_mean

def knn_predict(k):
    preds = np.empty_like(C_val)
    for i in range(len(val_idx)):
        dists = np.linalg.norm(d_train_nm - d_val_nm[i][None, :], axis=1)
        nn = np.argsort(dists)[:k]
        preds[i] = C_train[nn].mean(axis=0)
    return preds

print(f"\nNearest-neighbor baseline (using actual training-sample coefficients, "
      f"no fitted regression) -- field reconstruction error on validation set:")
for k in [1, 3, 5, 10, 20]:
    C_pred_knn = knn_predict(k)
    err_knn = np.linalg.norm(reconstruct_from_coeffs(C_pred_knn) - field_matrix_val, axis=1) / ref_norm
    print(f"  k={k:3d}: {100*err_knn.mean():6.2f}%  (mean),  {100*np.median(err_knn):6.2f}% (median)")

print(f"\n  For reference (from Compare_MLP.py run): Linear=89.39%, RBF=86.65%, MLP=93.60%")
print("  (if k-NN is comparable to or worse than these, local lookup doesn't help either -- "
      "confirms there's no usable local OR global structure in diameter space for this target)")

# ============================================================
# DECISIVE TEST: repeat everything on the RAW Tidy3D field (no LPA
# subtraction) instead of the residual. If diameter -> raw-field-PCA-coeff
# is smooth/learnable while diameter -> residual-PCA-coeff is not, the
# roughness is being INTRODUCED by the LPA-subtraction step, not inherent
# to the physics. If raw field is ALSO rough, the physics itself is rough.
# ============================================================
print("\n" + "=" * 70)
print("RAW FIELD (no LPA subtraction) -- same diagnostics")
print("=" * 70)

raw_up_flat = tidy_fields_up.reshape(n_diam, -1)
raw_down_flat = tidy_fields_down.reshape(n_diam, -1)
raw_field_matrix = np.hstack([raw_up_flat, raw_down_flat])

raw_train_mat = raw_field_matrix[train_idx]
raw_val_mat = raw_field_matrix[val_idx]

raw_train_mean = raw_train_mat.mean(axis=0, keepdims=True)
raw_centered = raw_train_mat - raw_train_mean
rU, rS, rVh = np.linalg.svd(raw_centered, full_matrices=False)
rS = rS / np.sqrt(len(train_idx) - 1)
raw_evr = rS ** 2 / np.sum(rS ** 2)
raw_cumvar = np.cumsum(raw_evr)
raw_relevant_comps = np.argmax(raw_cumvar >= variance_threshold) + 1
raw_components = rVh[:raw_relevant_comps]

print(f"Raw field: {raw_relevant_comps} components explain {variance_threshold*100:.0f}% "
      f"(vs {relevant_comps} for the residual)")

# validation reconstruction error (raw field's own version of step 11)
raw_centered_val = raw_val_mat - raw_train_mean
raw_C_val = raw_centered_val @ raw_components.conj().T
raw_recon_val = raw_C_val @ raw_components + raw_train_mean
raw_ref_norm = np.linalg.norm(raw_centered_val, axis=1)
raw_recon_err = np.linalg.norm(raw_recon_val - raw_val_mat, axis=1) / raw_ref_norm
residual_recon_val = C_val @ components + train_mean
residual_recon_err = np.linalg.norm(residual_recon_val - field_matrix_val, axis=1) / ref_norm
print(f"Raw field validation reconstruction error (step-11 equivalent): "
      f"mean={raw_recon_err.mean():.4f} (vs {residual_recon_err.mean():.4f} for residual)")

raw_C_train = raw_centered @ raw_components.conj().T

# pairwise smoothness: diam distance vs coefficient distance (same dd as before,
# since d_train_nm/train_idx are unchanged)
raw_C_train_real = np.hstack([raw_C_train.real, raw_C_train.imag])
raw_coeff_dist = squareform(pdist(raw_C_train_real))
raw_cd = raw_coeff_dist[iu]
raw_corr = np.corrcoef(dd, raw_cd)[0, 1]
print(f"\nPairwise diam-distance vs coeff-distance correlation, RAW field: {raw_corr:.4f} "
      f"(vs {corr:.4f} for residual)")

raw_cd_close = raw_cd[close_order]
print(f"Among closest 5% diam-pairs: raw coeff dist mean={raw_cd_close.mean():.4f}, "
      f"median={np.median(raw_cd_close):.4f}  "
      f"(vs population mean={raw_cd.mean():.4f}, median={np.median(raw_cd):.4f})")

# quick linear surrogate on raw field, same recipe as Compare_MLP.py step 13
A_train = np.hstack([d_train, np.ones((d_train.shape[0], 1))])
W_lin_raw, *_ = np.linalg.lstsq(A_train, raw_C_train, rcond=None)
A_val = np.hstack([d_val, np.ones((d_val.shape[0], 1))])
raw_C_val_pred_lin = A_val @ W_lin_raw
raw_recon_pred = raw_C_val_pred_lin @ raw_components + raw_train_mean
raw_err_lin = np.linalg.norm(raw_recon_pred - raw_val_mat, axis=1) / raw_ref_norm
print(f"\nRaw-field LINEAR surrogate field-reconstruction error: {100*raw_err_lin.mean():.2f}% "
      f"(vs residual Linear=89.39%)")
print("\n(if raw-field numbers are dramatically better than residual numbers, "
      "the LPA subtraction is introducing the roughness -- switch the pipeline "
      "to predict raw field directly. If raw-field is similarly bad, the "
      "roughness is inherent to the physics itself.)")

# ============================================================
# FEATURE ENGINEERING TEST: neighbor-diameter-difference features instead of
# raw diameters. Pillar layout from Tidy3D.py's build_sim: offsets =
# (arange(3)-1)*pitch, structures built via product(offsets, offsets) with
# x as the outer loop, y as the inner loop -- so pillar index k sits at
# grid position (row=k//3, col=k%3):
#   [0 1 2]
#   [3 4 5]
#   [6 7 8]
# Near-field coupling between adjacent (edge-sharing) pillars is the
# hybridization mechanism hypothesized to drive sharp sensitivity -- so
# build features from the 12 nearest-neighbor pairwise diameter DIFFERENCES
# (6 horizontal + 6 vertical edges) instead of the 9 raw diameters, and
# check whether distance in THIS feature space correlates better with
# coefficient distance than raw diameter distance did.
# ============================================================
print("\n" + "=" * 70)
print("FEATURE ENGINEERING: neighbor-diameter-difference features")
print("=" * 70)

neighbor_edges = [
    (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),   # horizontal (same row)
    (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8),   # vertical (same column)
]

def neighbor_diff_features(d_nm):
    """d_nm: (n_samples, 9) -> (n_samples, 12) pairwise neighbor differences."""
    return np.stack([d_nm[:, i] - d_nm[:, j] for i, j in neighbor_edges], axis=1)

nd_train = neighbor_diff_features(d_train_nm)   # (n_train, 12)
nd_val = neighbor_diff_features(d_val_nm)

nd_dist = squareform(pdist(nd_train))
nd_dd = nd_dist[iu]

nd_corr = np.corrcoef(nd_dd, cd)[0, 1]
print(f"Pairwise neighbor-diff-distance vs residual-coeff-distance correlation: "
      f"{nd_corr:.4f}  (vs raw-diameter-distance correlation: {corr:.4f})")

nd_close_order = np.argsort(nd_dd)[:k_close]
nd_cd_close = cd[nd_close_order]
print(f"Among closest 5% neighbor-diff-distance pairs: coeff dist mean={nd_cd_close.mean():.4f}, "
      f"median={np.median(nd_cd_close):.4f}  (vs population mean={cd.mean():.4f}, median={np.median(cd):.4f})")
print(f"(compare to raw-diameter version: closest-5% mean was {cd_close.mean():.4f} "
      f"vs population {cd.mean():.4f})")

# Standardize neighbor-diff features and fit the same linear/RBF-style
# surrogate recipe, but using these 12 features as input instead of the
# raw 9 standardized diameters.
nd_mean = nd_train.mean(axis=0, keepdims=True)
nd_std = nd_train.std(axis=0, keepdims=True)
nd_train_std = (nd_train - nd_mean) / nd_std
nd_val_std = (nd_val - nd_mean) / nd_std

A_train_nd = np.hstack([nd_train_std, np.ones((nd_train_std.shape[0], 1))])
W_lin_nd, *_ = np.linalg.lstsq(A_train_nd, C_train, rcond=None)
A_val_nd = np.hstack([nd_val_std, np.ones((nd_val_std.shape[0], 1))])
C_val_pred_lin_nd = A_val_nd @ W_lin_nd
recon_pred_nd = C_val_pred_lin_nd @ components + train_mean
err_lin_nd = np.linalg.norm(recon_pred_nd - field_matrix_val, axis=1) / ref_norm
print(f"\nLinear surrogate using neighbor-diff features: {100*err_lin_nd.mean():.2f}% "
      f"(vs raw-diameter Linear=89.39%)")

# Also try combining raw diameters AND neighbor-diff features (union), in
# case the map depends on both absolute diameter and local detuning.
A_train_combo = np.hstack([d_train, nd_train_std, np.ones((d_train.shape[0], 1))])
W_lin_combo, *_ = np.linalg.lstsq(A_train_combo, C_train, rcond=None)
A_val_combo = np.hstack([d_val, nd_val_std, np.ones((d_val.shape[0], 1))])
C_val_pred_combo = A_val_combo @ W_lin_combo
recon_pred_combo = C_val_pred_combo @ components + train_mean
err_lin_combo = np.linalg.norm(recon_pred_combo - field_matrix_val, axis=1) / ref_norm
print(f"Linear surrogate using RAW + neighbor-diff features combined: "
      f"{100*err_lin_combo.mean():.2f}%")

print("\n(if neighbor-diff correlation/errors are meaningfully better than raw-diameter "
      "versions, the hybridization hypothesis has support -- re-parameterize the real "
      "surrogate's input this way. If they're about the same, this isn't the driver "
      "of the roughness either.)")
