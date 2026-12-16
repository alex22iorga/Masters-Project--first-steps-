import numpy as np

# Training runs to combine: (label, OUT_DIR). They must share the same data,
# split and validation targets.
RUNS = [
    ("previous", "8192_Outputs_Compare_v12_GNN"),
    ("current", "8192_Outputs_Compare_v13_GNN"), # v13 doesn't exist yet, but v12 does, so this is just an example. 
                                                 # If we actually want to run this, we can use v11 and v12 for example. 
]
if len(RUNS) < 2:
    raise ValueError("an ensemble needs at least two runs")

# Load the model data and validation fields for each run. The model data contains
# the mean residual and PCA basis for each run, while the validation fields contain
# the predicted residual-PCA coefficients and the Tidy3D and reference fields.
md = [np.load(f"{d}/gnn_model/model_data.npz") for _, d in RUNS]
vf = [np.load(f"{d}/gnn_model/val_fields.npz") for _, d in RUNS]

# Check that every run has the predicted residual-PCA coefficients in its validation fields.
for (_, d), v in zip(RUNS, vf):
    if "C_val_pred" not in v.files:
        raise RuntimeError(f"'{d}/gnn_model/val_fields.npz' has no C_val_pred -- that run was saved by an "
                           "older compare_v*_GNN.py; retrain it with the current script")

# Every run must score the same validation samples against the same targets
val_idx = md[0]["val_idx"]
n_val = len(val_idx)
tidy = vf[0]["tidy_val"].reshape(n_val, -1)       # Tidy3D target fields
ref = vf[0]["reference_val"].reshape(n_val, -1)   # alpha_up*CDA reference fields

# Check that every run has the same validation split and targets. The residual every model learns is
# then the same for all runs, so it's computed once, from the first run's fields.
for (_, d), m, v in zip(RUNS[1:], md[1:], vf[1:]):
    if not (np.array_equal(m["val_idx"], val_idx)
            and np.array_equal(v["tidy_val"].reshape(n_val, -1), tidy)
            and np.array_equal(v["reference_val"].reshape(n_val, -1), ref)):
        raise RuntimeError(f"'{d}' used a different split or data than '{RUNS[0][1]}' -- can't combine them")

res_true = tidy - ref  # the residual every model learns


def spread(res_mean):
    """The residual metric's denominator, ||true residual - mean residual||. Each run's
    mean residual comes from its own inner-train split (which GNN_SEED changes), so each
    run is scored against its own, as in its training table."""
    return np.linalg.norm(res_true - res_mean, axis=1)

# Each run's predicted residual field, rebuilt with its OWN PCA basis
preds = [v["C_val_pred"] @ m["res_comps"] + m["res_mean"] for m, v in zip(md, vf)]


def errors(pred, res_mean):
    """Per-sample errors, exactly as in the training script's two tables:
    residual error relative to the residual's spread, and full-field error
    (alpha_up*CDA + predicted residual vs Tidy3D) relative to the Tidy3D field."""
    res = np.linalg.norm(pred - res_true, axis=1) / spread(res_mean)
    full = np.linalg.norm(ref + pred - tidy, axis=1) / np.linalg.norm(tidy, axis=1)
    return res, full


def row(label, pred, res_mean):
    res, full = errors(pred, res_mean)
    print(f"{label:>22} | {100*res.mean():6.2f}% / {100*np.median(res):6.2f}%      | "
          f"{100*full.mean():6.2f}% / {100*np.median(full):6.2f}%")

# Print the table of each run's mean and median errors, relative to its own mean residual
print(f"{'Model':>22} | residual mean / median | full-field rel mean / median")
print("-" * 76)
for (label, _), p, m in zip(RUNS, preds, md):
    row(label, p, m["res_mean"])
print("-" * 76)

# The average of the runs' predicted residuals, scored against their averaged mean residual
ens_res_mean = np.mean([m["res_mean"] for m in md], axis=0)   # Mean residual across all runs
mean_pred = np.mean(preds, axis=0)                            # Mean predicted residual across all runs
row(f"average of {len(RUNS)}", mean_pred, ens_res_mean)