import numpy as np
from scipy.spatial.distance import pdist, squareform

# ============================================================
# Is the LPA (isolated-pillar + linear propagation) model itself smooth in
# diameter space, as opposed to the empirically-measured Tidy3D map which
# we already showed is rough? LPA has no pillar-pillar near-field coupling
# by construction, so it's a strong candidate to be much smoother -- but
# it also models per-pillar Mie/Fabry-Perot-like resonances, which can be
# steep (though still continuous) near resonance. Test directly rather
# than assume either way.
# ============================================================

LPA_FILENAME = "LPA_3x3_predicted_fields.npz"
lpa_data = np.load(LPA_FILENAME)
diams_nm = lpa_data["diameters_nm"]      # (n, 9)
field_up = lpa_data["field_up"]          # (n, nx, ny), complex
field_down = lpa_data["field_down"]      # (n, nx, ny), complex

n = diams_nm.shape[0]
print(f"Loaded {n} LPA samples")

up_flat = field_up.reshape(n, -1)
down_flat = field_down.reshape(n, -1)
field_matrix = np.hstack([up_flat, down_flat])

rng = np.random.default_rng(0)
shuffled_idx = rng.permutation(n)
n_train = max(1, round(n * 0.8))
train_idx = np.sort(shuffled_idx[:n_train])
val_idx = np.sort(shuffled_idx[n_train:])

field_matrix_train = field_matrix[train_idx]
train_mean = field_matrix_train.mean(axis=0, keepdims=True)
centered = field_matrix_train - train_mean
U, S, Vh = np.linalg.svd(centered, full_matrices=False)
S = S / np.sqrt(len(train_idx) - 1)
evr = S ** 2 / np.sum(S ** 2)
cumvar = np.cumsum(evr)
relevant_comps = np.argmax(cumvar >= 0.995) + 1
components = Vh[:relevant_comps]
print(f"LPA field: {relevant_comps} components explain 99.5% of variance")

C_train = centered @ components.conj().T
d_train_nm = diams_nm[train_idx]

diam_dist = squareform(pdist(d_train_nm))
C_train_real = np.hstack([C_train.real, C_train.imag])
coeff_dist = squareform(pdist(C_train_real))

iu = np.triu_indices(len(train_idx), k=1)
dd = diam_dist[iu]
cd = coeff_dist[iu]

corr = np.corrcoef(dd, cd)[0, 1]
print(f"\nPearson correlation between pairwise diameter-distance and "
      f"pairwise LPA-coefficient-distance: {corr:.4f}")
print("(for reference: Tidy3D residual was 0.27, Tidy3D raw field was 0.21 -- "
      "if LPA is much higher than these, LPA's own map is meaningfully smoother)")

n_pairs = len(dd)
k_close = max(1, n_pairs // 20)
close_order = np.argsort(dd)[:k_close]
cd_close = cd[close_order]
print(f"\nAmong closest 5% diameter-pairs: coeff dist mean={cd_close.mean():.4f}, "
      f"median={np.median(cd_close):.4f}  (vs population mean={cd.mean():.4f}, "
      f"median={np.median(cd):.4f})")

# quick linear surrogate fit, same recipe as before, to get an apples-to-apples
# field-reconstruction error number
d_mean = d_train_nm.mean(axis=0, keepdims=True)
d_std = d_train_nm.std(axis=0, keepdims=True)
d_train = (d_train_nm - d_mean) / d_std
d_val_nm = diams_nm[val_idx]
d_val = (d_val_nm - d_mean) / d_std

field_matrix_val = field_matrix[val_idx]
centered_val = field_matrix_val - train_mean
C_val = centered_val @ components.conj().T
ref_norm = np.linalg.norm(centered_val, axis=1)

A_train = np.hstack([d_train, np.ones((d_train.shape[0], 1))])
W_lin, *_ = np.linalg.lstsq(A_train, C_train, rcond=None)
A_val = np.hstack([d_val, np.ones((d_val.shape[0], 1))])
C_val_pred = A_val @ W_lin
recon_pred = C_val_pred @ components + train_mean
err_lin = np.linalg.norm(recon_pred - field_matrix_val, axis=1) / ref_norm
print(f"\nLinear surrogate field-reconstruction error on LPA data: {100*err_lin.mean():.2f}% "
      f"(vs Tidy3D residual Linear=89.39%, Tidy3D raw field Linear=88.50%)")

print("\n(if this number is dramatically lower than ~88-89%, LPA's own diameter-dependence "
      "is smooth/learnable, and the roughness we found is specifically an artifact of "
      "real near-field pillar coupling that LPA doesn't model -- supporting the "
      "gradient-based/adjoint-through-LPA approach. If it's similarly bad, even the "
      "coupling-free single-pillar model is rough in 9-D, which would be a more serious "
      "problem for ANY approach, gradient-based included.)")
