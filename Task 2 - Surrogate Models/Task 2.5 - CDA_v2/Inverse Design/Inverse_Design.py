import os
import json
import time
import pickle
import numpy as np
from scipy.interpolate import RegularGridInterpolator, interp1d
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)  # saved weights are float64; must be set before any JAX op
from CDA_physics_v2 import solve_dipoles_batch, LATTICE_PERIOD_UM, DZ_MONITOR_UM, PILLAR_POS_UM
from CDA_field_v2 import propagation_kernel_tiled, WL_UM, GRID_SIZE, KERNEL_N_RINGS

# Configuration
RUN_DIR = "8192_Outputs_Compare_v12_GNN"  # training run whose model to load
MODEL_DIR = os.path.join(RUN_DIR, "gnn_model")
OUT_DIR = os.path.join(RUN_DIR, "inverse_design")

PREDICT_CHUNK = 1024  # batch size for large surrogate evaluations

if not os.path.isdir(MODEL_DIR):
    raise FileNotFoundError(f"'{os.path.abspath(MODEL_DIR)}' not found -- run this from the folder compare_v12_GNN.py "
                            "ran in, once it has saved the trained model (it does so right after training).")
os.makedirs(OUT_DIR, exist_ok=True)

_T0 = time.time()
summary_lines = []


def stage(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def log(line=""):
    print(line, flush=True)
    summary_lines.append(str(line))


def write_summary():
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write("\n".join(summary_lines) + "\n")


def fail(msg):
    """Raise, but log why and write summary.txt first, so a failed run never
    leaves an earlier run's summary looking current."""
    log(f"\nFAILED: {msg}")
    write_summary()
    raise RuntimeError(msg)


# Load the trained model and the validation fields (see the training script's
# section 12a for what each file holds)
with open(os.path.join(MODEL_DIR, "config.json")) as f:
    cfg = json.load(f)
with open(os.path.join(MODEL_DIR, "params.pkl"), "rb") as f:
    params = jax.tree_util.tree_map(jnp.asarray, pickle.load(f))
with np.load(os.path.join(MODEL_DIR, "model_data.npz")) as f:
    md = dict(f)  # plain arrays: an NpzFile re-reads on every access
val_idx = md["val_idx"]
with np.load(os.path.join(MODEL_DIR, "val_fields.npz")) as f:
    tidy_val = f["tidy_val"].reshape(len(val_idx), -1)            # (n_val, P) Tidy3D targets
    reference_val = f["reference_val"].reshape(len(val_idx), -1)  # alpha_up*CDA the GNN was trained against
    C_val_saved = f["C_val_pred"] if "C_val_pred" in f.files else None  # the trained GNN's validation predictions

alpha_up = complex(md["alpha_up"])
res_mean, res_comps = md["res_mean"], md["res_comps"]  # (1, P), (n_modes, P); P = cropped grid pixels
n_modes = res_comps.shape[0]
x_up, y_up = md["x_coords_up"], md["y_coords_up"]      # cropped Tidy3D grid
diams_all = md["tidy_diams_nm"]                        # (N, 9), in the training script's sample order
d_grid_nm = md["d_grid_nm"]                            # the 11 diameters every design is built from
d_min, d_max, PITCH_NM = cfg["d_min"], cfg["d_max"], cfg["PITCH_NM"]
assert n_modes == cfg["n_modes"] and tidy_val.shape[1] == res_comps.shape[1] == len(x_up) * len(y_up)
if cfg["USE_ABSORPTION_FEATURE"] or cfg["USE_LOCAL_FIELD_FEATURE"]:
    fail("model was trained with the absorption or local-field node feature, which this script doesn't build")

# Which CDA the GNN was trained against: the two reference files differ only in
# include_self_image (CDA_field_v2.py run with and without the self-image term)
_REFERENCE_FILES = {"CDA_3x3_predicted_fields.npz": True,
                    "CDA_3x3_predicted_fields_no_self_image.npz": False}
if cfg["LPA_FILENAME"] not in _REFERENCE_FILES:
    fail(f"model was trained against '{cfg['LPA_FILENAME']}', which this script can't rebuild "
         f"(it knows {list(_REFERENCE_FILES)})")
    
INCLUDE_SELF_IMAGE = _REFERENCE_FILES[cfg["LPA_FILENAME"]]
log(f"Loaded ./{MODEL_DIR}/: best epoch {cfg['best_epoch']} (inner-dev err {100*cfg['best_inner_dev_err']:.2f}%), "
    f"{n_modes} residual modes, {len(diams_all)} designs, {len(val_idx)} validation targets")
write_summary()  # replaces an earlier run's summary.txt straight away


# GNN residual surrogate - copied from compare_v12_GNN.py (sections 3, 9, 10, 11, 12)
# and fed the saved statistics, so it predicts exactly what the trained model
# predicted there (checked in step 0)

# Interpolate t(d) and r(d) separately for real and imaginary parts (cubic)
_t_re = interp1d(d_grid_nm, md["t_grid"].real, kind="cubic")
_t_im = interp1d(d_grid_nm, md["t_grid"].imag, kind="cubic")
_r_re = interp1d(d_grid_nm, md["r_grid"].real, kind="cubic")
_r_im = interp1d(d_grid_nm, md["r_grid"].imag, kind="cubic")

# Edge connectivity and the saved normalisation statistics for node, edge-pair, and global features
_EDGE_SRC, _EDGE_DST = md["edge_src"], md["edge_dst"]
_NF_MEAN, _NF_STD = md["nf_mean"], md["nf_std"]
_GF_MEAN, _GF_STD = md["gf_mean"], md["gf_std"]
_EP_MEAN, _EP_STD = md["ep_mean"], md["ep_std"]

# Convert the edge connectivity and the static edge features to JAX arrays once, so they can be used in jitted functions
_SRC = jnp.asarray(_EDGE_SRC)
_DST = jnp.asarray(_EDGE_DST)
_EDGE_STATIC = jnp.asarray(md["edge_static"])
_AGG_SEL = jnp.asarray(md["agg_sel"])

# Copied functions to compute the GNN's node, edge-pair, and global features from a batch of designs (n, 9) diameters
def t_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _t_re(d_nm) + 1j * _t_im(d_nm)

def r_of_d(d_nm):
    d_nm = np.clip(d_nm, d_min, d_max)
    return _r_re(d_nm) + 1j * _r_im(d_nm)

def node_features_raw(diams_nm_matrix):
    """(n, 9) diameters -> (n, 9, NF_DIM) [d, Re t, Im t, Re r, Im r] per node."""
    t = t_of_d(diams_nm_matrix)
    r = r_of_d(diams_nm_matrix)
    return np.stack([diams_nm_matrix, t.real, t.imag, r.real, r.imag], axis=-1)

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

def global_features(diams_nm_matrix):
    return (global_features_raw(diams_nm_matrix) - _GF_MEAN) / _GF_STD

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

def edge_pair_features(diams_nm_matrix):
    return (edge_pair_features_raw(diams_nm_matrix) - _EP_MEAN) / _EP_STD

def stacked_to_complex(C_stacked):
    n = C_stacked.shape[1] // 2
    return C_stacked[:, :n] + 1j * C_stacked[:, n:]

def _mlp_apply(layers, x):
    for layer in layers[:-1]:
        x = jax.nn.gelu(x @ layer["W"] + layer["b"])
    last = layers[-1]
    return x @ last["W"] + last["b"]

def gnn_forward(params, node_feats, edge_pair_feats, global_feats):
    """node_feats: (B, 9, NF_DIM) standardized; edge_pair_feats: (B, E, EP_DIM)
    standardized (see compare_v12_GNN.py section 10); global_feats: (B, N_GLOBAL) standardized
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

@jax.jit
def _forward_jit(params, x, e, g):
    return gnn_forward(params, x, e, g)

def predict_C(params, x, e, g):
    y = np.asarray(_forward_jit(params, jnp.asarray(x), jnp.asarray(e), jnp.asarray(g)))
    return stacked_to_complex(y)

def regrid_complex_to(field, x_src, y_src, x_dst, y_dst):
    """Bilinearly interpolates a complex 2D field from (x_src, y_src) onto
    the (x_dst, y_dst) target grid, real and imaginary parts separately."""
    interp_re = RegularGridInterpolator((x_src, y_src), np.real(field), bounds_error=False, fill_value=0.0)
    interp_im = RegularGridInterpolator((x_src, y_src), np.imag(field), bounds_error=False, fill_value=0.0)
    Xd, Yd = np.meshgrid(x_dst, y_dst, indexing="ij")
    pts = np.stack([Xd.ravel(), Yd.ravel()], axis=-1)
    return (interp_re(pts) + 1j * interp_im(pts)).reshape(Xd.shape)


# New functions to predict the GNN's residual-PCA coefficients and the full-field residuals from a batch of designs
def gnn_coeffs(d):
    """(n, 9) designs -> (n, n_modes) predicted complex residual-PCA coefficients."""
    C = []
    for s in range(0, len(d), PREDICT_CHUNK):
        db = d[s:s + PREDICT_CHUNK]
        C.append(predict_C(params, node_features(db), edge_pair_features(db), global_features(db)))
    return np.concatenate(C)

def gnn_residual(d):
    """(n, 9) designs -> (n, P) predicted residual fields, res_mean + C @ res_comps."""
    return gnn_coeffs(d) @ res_comps + res_mean


# 0. Consistency checks: the rebuilt GNN and CDA must reproduce the trained
# surrogate, or the counts in step 1 score a different model.
log("\n=== 0. CONSISTENCY CHECKS ===")
# Exact per-sample check of the rebuilt GNN against the predictions the
# training run saved for the same validation designs
if C_val_saved is None:
    fail(f"'{MODEL_DIR}/val_fields.npz' has no C_val_pred -- it was saved by an older compare_v12_GNN.py; "
         "rerun training")
_C_rebuilt = gnn_coeffs(diams_all[val_idx])
_gnn_err = np.max(np.abs(_C_rebuilt - C_val_saved)) / np.max(np.abs(C_val_saved))
log(f"Rebuilt GNN vs the training run's saved validation predictions: max rel diff {_gnn_err:.1e}")
if not _gnn_err <= 1e-9:   # written this way so a NaN fails too
    fail("Rebuilt GNN doesn't reproduce the trained model's predictions.")
write_summary()


# CDA propagation kernel on the cropped Tidy3D grid (built once, then cached)
_KERNEL_CACHE = os.path.join(OUT_DIR, "cda_kernel_tidy3d_grid.npz")
_KERNEL_KEY = np.array([WL_UM, DZ_MONITOR_UM, KERNEL_N_RINGS, GRID_SIZE, LATTICE_PERIOD_UM, *PILLAR_POS_UM.ravel()])
K_CDA = None
if os.path.exists(_KERNEL_CACHE):
    try:
        with np.load(_KERNEL_CACHE) as c:
            if (c["x"].shape == x_up.shape and c["y"].shape == y_up.shape and np.allclose(c["x"], x_up)
                    and np.allclose(c["y"], y_up) and np.array_equal(c["key"], _KERNEL_KEY)):
                K_CDA = c["K"]
    except Exception as e:   # truncated or older-format cache: just rebuild it
        stage(f"Ignoring unreadable kernel cache '{_KERNEL_CACHE}' ({e!r})")
_KERNEL_FROM_CACHE = K_CDA is not None
if _KERNEL_FROM_CACHE:
    stage(f"Loaded CDA kernel from '{_KERNEL_CACHE}'")
else:
    _dx = LATTICE_PERIOD_UM / GRID_SIZE
    cda_grid_um = np.linspace(-LATTICE_PERIOD_UM / 2, LATTICE_PERIOD_UM / 2, GRID_SIZE, endpoint=False) + _dx / 2
    stage(f"Building CDA propagation kernel on the {GRID_SIZE}x{GRID_SIZE} native grid")
    kxx, kxy = propagation_kernel_tiled(cda_grid_um, cda_grid_um, WL_UM)
    K_CDA = np.stack([regrid_complex_to(k, cda_grid_um, cda_grid_um, x_up, y_up).ravel()
                      for k in (*kxx, *kxy)])  # (18, P)
    with open(_KERNEL_CACHE + ".tmp", "wb") as f:
        np.savez(f, K=K_CDA, x=x_up, y=y_up, key=_KERNEL_KEY)
    os.replace(_KERNEL_CACHE + ".tmp", _KERNEL_CACHE)
    stage("  CDA kernel built and cached")


# alpha_up*CDA for every dataset design. The CDA's t(d) is the model's own t_of_d:
# CDA_field_v2.py solved with the same t_of_d_cache.npz table the training run
# read and saved (checked just below)
stage("alpha_up*CDA for all dataset designs...")
cda_all = alpha_up * (solve_dipoles_batch(diams_all, t_of_d, WL_UM, include_self_image=INCLUDE_SELF_IMAGE) @ K_CDA)
cda_val = cda_all[val_idx]

# The rebuilt alpha_up*CDA against the reference fields the GNN was trained on
_cda_err = np.max(np.linalg.norm(cda_val - reference_val, axis=1) / np.linalg.norm(reference_val, axis=1))
log(f"Rebuilt alpha_up*CDA vs the training run's reference fields: max rel diff {_cda_err:.1e}")
if np.isnan(_cda_err) or _cda_err > 1e-6:
    fail("Rebuilt CDA doesn't match the reference fields the GNN was trained against, so the counts would score a "
         "different surrogate. "
         + (f"The kernel came from '{_KERNEL_CACHE}': delete it and rerun first. If it still fails, "
            if _KERNEL_FROM_CACHE else "")
         + f"CDA_physics_v2.py/CDA_field_v2.py or t_of_d_cache.npz changed numerically since {cfg['LPA_FILENAME']} was "
         "written -- revert that, or regenerate the file with the current code and retrain.")

# res_mean, res_comps and the saved Tidy3D fields aren't covered by the two
# checks above: this should equal the training run's GNN full-field error
err_full = (np.linalg.norm(cda_val + _C_rebuilt @ res_comps + res_mean - tidy_val, axis=1)
            / np.linalg.norm(tidy_val, axis=1))
log(f"Full-field relative error on validation: mean {100*err_full.mean():.2f}%, median {100*np.median(err_full):.2f}% "
    f"(should match the GNN full-field row of ./{RUN_DIR}/summary.txt)")
write_summary()
del cda_val, reference_val, _C_rebuilt   # not needed after step 0 (the two fields are ~118 MB each)


# 1. Identification test
log(f"\n=== 1. IDENTIFICATION (each validation target's Tidy3D field vs the surrogate fields of all "
    f"{len(diams_all)} dataset designs) ===")
sur_all = cda_all + gnn_residual(diams_all)


def best_match(cands, targets):
    """For each target, the row of cands closest to it.
    ||T - S||^2 = ||T||^2 + ||S||^2 - 2 Re<T, S>, and ||T||^2 is the same for
    every candidate of one target, so it's dropped."""
    s2 = np.sum(np.abs(cands) ** 2, axis=1) # squared norms for all candidates
    best = np.empty(len(targets), dtype=int)
    for i, t in enumerate(targets):
        best[i] = np.argmin(s2 - 2 * (cands @ t.conj()).real)
    return best

best = {}
for key, name, make_cands in [("gnn", "CDA + GNN", lambda: sur_all),
                              ("mean", "CDA + mean residual", lambda: cda_all + res_mean),
                              # ("cda", "CDA only", lambda: cda_all),
                              ]:
    best[key] = best_match(make_cands(), tidy_val)
    n_found = np.sum(best[key] == val_idx)
    log(f"{name:>19}: correct design identified for {n_found} / {len(val_idx)} validation targets "
        f"({100 * n_found / len(val_idx):.1f}%)")
log(f"(identified = d_true's surrogate field is the closest to the target's Tidy3D field of all {len(diams_all)} "
    "dataset designs. CDA + mean residual adds the same mean residual field to every candidate, so its gap to "
    "CDA + GNN is what the design-dependent GNN correction adds.)")

np.savez(os.path.join(OUT_DIR, "identification_results.npz"), val_idx=val_idx,
         **{f"best_{key}": b for key, b in best.items()})
write_summary()
stage(f"Done -- results in ./{OUT_DIR}/")
