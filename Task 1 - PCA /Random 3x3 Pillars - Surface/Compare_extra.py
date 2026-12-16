# This represents an addition to "Compare.py"
# The code below presents 3 different concepts"

# Step 16 - Inverse Design

# Given a target field's coefficients, searches diameter-space to find diameters whose 
# surrogate-predicted field matches the target (using whichever surrogate it is selected). 
# Run over every validation sample, it also flags "degenerate" cases: where the recovered diameters 
# look very different from the true ones, yet still reproduce the target field almost exactly, 
# meaning multiple valid designs exist rather than the fit having failed.


# Step 17 — C4v symmetry sanity check
# The 3×3 pillar layout has known geometric symmetries (90° rotations, mirror axes). 
# This checks whether the PCA mode shapes respect that symmetry — singular values should occur 
# in near-degenerate pairs for modes that transform together, and rotating/mirroring a mode's spatial map 
# should map it back onto itself or its degenerate partner. It's a physics sanity check on the learned modes,
# independent of any surrogate.

# Step 18 — Ground-truth verification
# The only step that closes the loop with reality: takes diameters recovered in step 16 
# (prioritizing degeneracy-flagged samples, plus the worst non-degenerate case as a control), 
# submits a small real Tidy3D batch simulation at those diameters (with a hard cost cap), 
# reruns the real LPA solver at the same diameters, and compares the actual resulting field residual against 
# what the surrogate predicted — checking whether the whole surrogate+optimization pipeline genuinely works, 
# not just whether it's internally consistent with itself.






# Which surrogate feeds inverse design (step 16) and the costed ground-truth
# verification (step 18). - "mlp" "rbf", or "linear"
INVERSE_DESIGN_SURROGATE = "mlp"



# 16. Inverse design: recover diameters from a target field, by
#     optimizing over the cheap surrogate (not a direct inverse regression)
DIAM_LOWER_NM, DIAM_UPPER_NM = 70.0, 170.0  # matches Tidy3D.py's LHS bounds (converted to nm)

def coeffs_from_diam_nm(d_nm_row, surrogate="rbf"):
    d_std_row = (d_nm_row - d_mean) / d_std
    if surrogate == "rbf":
        return predict_rbf(l_best, d_train, W_rbf, d_std_row)[0]
    if surrogate == "mlp":
        return predict_mlp(d_std_row)[0]
    return predict_linear(d_std_row)[0]

def objective(d_nm_flat, c_target, surrogate="rbf"):
    diff = coeffs_from_diam_nm(d_nm_flat[None, :], surrogate) - c_target
    return float(np.real(np.vdot(diff, diff)))

def invert_target(c_target, surrogate="rbf", n_restarts=10, seed=0):
    rng = np.random.default_rng(seed)
    bounds = [(DIAM_LOWER_NM, DIAM_UPPER_NM)] * 9
    best_result = None
    for _ in range(n_restarts):
        d0 = rng.uniform(DIAM_LOWER_NM, DIAM_UPPER_NM, size=9)
        res = minimize(objective, d0, args=(c_target, surrogate), method="L-BFGS-B", bounds=bounds)
        if best_result is None or res.fun < best_result.fun:
            best_result = res
    return best_result


# Run the inversion over every held-out validation sample. A single demo
# sample only checks that the optimizer converges to *something* reasonable;
# looping over all of val_idx is what actually measures how well the chosen
# surrogate + optimization perform as an inverse-design pipeline, and gives a
# mean/spread instead of one anecdote.
n_val = len(val_idx)
recovered_d_all = np.empty((n_val, 9))
pct_err_all = np.empty((n_val, 9))
coeff_resid_recovered_all = np.empty(n_val)
coeff_resid_true_all = np.empty(n_val)
field_relative_resid_all = np.empty(n_val)

for i in range(n_val):
    c_target = C_val[i]
    true_d = d_val_nm[i]
    result = invert_target(c_target, surrogate=INVERSE_DESIGN_SURROGATE, n_restarts=10, seed=i)
    recovered_d = result.x

    recovered_d_all[i] = recovered_d
    pct_err_all[i] = 100.0 * np.abs(recovered_d - true_d) / true_d
    coeff_resid_recovered_all[i] = np.sqrt(objective(recovered_d, c_target, surrogate=INVERSE_DESIGN_SURROGATE))
    coeff_resid_true_all[i] = np.sqrt(objective(true_d, c_target, surrogate=INVERSE_DESIGN_SURROGATE))

    # Degeneracy check: a large diameter error alone doesn't tell you whether
    # the surrogate/optimizer did a bad job, or whether several distinct
    # diameter combinations genuinely produce ~the same field (phase wraps
    # mod 2*pi make this possible). Compare field-space residual at the
    # recovered diameters against the true field -- if it's small while the
    # diameter error is large, that's a genuine inverse degeneracy, not a
    # fitting problem.
    field_recovered = reconstruct_from_coeffs(
        coeffs_from_diam_nm(recovered_d[None, :], surrogate=INVERSE_DESIGN_SURROGATE)[None, :]
    )[0]
    field_relative_resid_all[i] = np.linalg.norm(field_recovered - field_matrix_val[i]) / ref_norm[i]

mean_pct_err_per_sample = pct_err_all.mean(axis=1)
degenerate_flag = (field_relative_resid_all < 0.05) & (mean_pct_err_per_sample > 5.0)

print(f"\nInverse design check over {n_val} validation samples (surrogate={INVERSE_DESIGN_SURROGATE}):")
print(f"{'Sample':>8} {'Mean %err':>10} {'CoeffResid':>11} {'CoeffResid':>11} {'FieldResid':>11}  Flag")
print(f"{'':>8} {'(diam)':>10} {'(recovered)':>11} {'(true)':>11} {'':>11}")
for i, s in enumerate(val_idx):
    flag = "<- possible degeneracy" if degenerate_flag[i] else ""
    print(f"{s:>8} {mean_pct_err_per_sample[i]:>10.2f} {coeff_resid_recovered_all[i]:>11.4f} "
          f"{coeff_resid_true_all[i]:>11.4f} {field_relative_resid_all[i]:>11.4f}  {flag}")

print(f"\nSummary:")
print(f"  Mean % diameter error (avg over pillars & samples): {mean_pct_err_per_sample.mean():.2f} %")
print(f"  Median % diameter error (per-sample mean):          {np.median(mean_pct_err_per_sample):.2f} %")
print(f"  Mean field-space relative residual:                 {field_relative_resid_all.mean():.4f}")
print(f"  Samples flagged as possible inverse degeneracy:     {degenerate_flag.sum()}/{n_val}")

# Split the error stats by degenerate vs. non-degenerate, since averaging them
# together conflates two different things: a flagged sample recovered a
# valid-but-different diameter set (the inverse problem is genuinely
# non-unique there), while a non-flagged sample with high diameter error
# reflects an actual surrogate/optimizer shortfall. Lumping both into one
# mean hides which of the two is actually going on.
non_degenerate = ~degenerate_flag
print(f"\n  Non-degenerate samples ({non_degenerate.sum()}/{n_val}) -- reflects true surrogate/optimizer accuracy:")
if non_degenerate.any():
    print(f"    Mean % diameter error:   {mean_pct_err_per_sample[non_degenerate].mean():.2f} %")
    print(f"    Median % diameter error: {np.median(mean_pct_err_per_sample[non_degenerate]):.2f} %")
    print(f"    Mean field-space residual: {field_relative_resid_all[non_degenerate].mean():.4f}")
else:
    print("    (none)")

print(f"  Degenerate-flagged samples ({degenerate_flag.sum()}/{n_val}) -- diameter error here is expected, not a failure:")
if degenerate_flag.any():
    print(f"    Mean % diameter error:   {mean_pct_err_per_sample[degenerate_flag].mean():.2f} %")
    print(f"    Median % diameter error: {np.median(mean_pct_err_per_sample[degenerate_flag]):.2f} %")
    print(f"    Mean field-space residual: {field_relative_resid_all[degenerate_flag].mean():.4f}")
else:
    print("    (none)")



# ============================================================
# 17. C4v symmetry sanity check on the PCA mode shapes
# ============================================================
# The 3x3 pillar arrangement has C4v point-group symmetry (90-deg rotations +
# mirrors about the array's own axes). That symmetry doesn't act on
# individual diameters -- it acts on the *mode shapes* the SVD extracts.
# Two things to check:
#   (a) singular values should occur in near-degenerate pairs for modes that
#       transform as a 2D irrep (e.g. an x/y tip-tilt-like pair);
#   (b) rotating/mirroring a mode's spatial map by a C4v operation should map
#       it back onto itself (singlet irrep) or into the span of its
#       degenerate partner (doublet irrep) -- not into some unrelated shape.
n_check = min(6, len(S))
rel_gaps = np.abs(np.diff(S[:n_check])) / S[:n_check - 1]

print("\nSingular value near-degeneracy check (top modes):")
for i in range(n_check - 1):
    tag = " <-- near-degenerate pair" if rel_gaps[i] < 0.05 else ""
    print(f"  S[{i}]={S[i]:.4g}  S[{i+1}]={S[i+1]:.4g}  rel. gap={rel_gaps[i]:.3f}{tag}")


def mode_spatial_maps(i):
    """Rebuilds mode i's up/down spatial maps (same slicing as step 10)."""
    v = Vh[i, :]
    up_size = residual_fields_up.shape[1] * residual_fields_up.shape[2]
    m_up = v[:up_size].reshape(residual_fields_up.shape[1], residual_fields_up.shape[2])
    m_down = v[up_size:].reshape(residual_fields_down.shape[1], residual_fields_down.shape[2])
    return m_up, m_down


def best_phase_overlap(a, b):
    """|<a, b>| normalised -- how well b lines up with a once an arbitrary
    overall complex phase/sign is factored out (1.0 = perfect match)."""
    a_flat, b_flat = a.ravel(), b.ravel()
    overlap = np.vdot(a_flat, b_flat)
    return np.abs(overlap) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-30)


square_grid = (residual_fields_up.shape[1] == residual_fields_up.shape[2])
if not square_grid:
    print("Grid is not square -- skipping rotation-based symmetry check "
          f"(up field is {residual_fields_up.shape[1:]}).")
else:
    print("\nC4v rotation/mirror check on top mode shapes:")
    for i in range(n_check):
        m_up, _ = mode_spatial_maps(i)

        rotated          = np.rot90(m_up)                       # 90-deg rotation
        mirror_vert      = np.flip(m_up, axis=0)                # mirror about horizontal axis
        mirror_horiz     = np.flip(m_up, axis=1)                # mirror about vertical axis
        mirror_diag      = m_up.T                                # mirror about main diagonal
        mirror_antidiag  = np.flip(m_up, axis=(0, 1)).T          # mirror about anti-diagonal

        transforms = {
            "90-deg rot":        rotated,
            "mirror (vert)":     mirror_vert,
            "mirror (horiz)":    mirror_horiz,
            "mirror (diag)":     mirror_diag,
            "mirror (antidiag)": mirror_antidiag,
        }
        overlaps = {name: best_phase_overlap(m_up, t) for name, t in transforms.items()}

        # If mode i is part of a near-degenerate pair, check whether each
        # transformed map falls inside the 2-D span of {mode i, partner}
        # rather than matching mode i alone -- expected for a doublet irrep.
        partner_idx = None
        for j in (i - 1, i + 1):
            if 0 <= j < n_check and abs(j - i) == 1 and rel_gaps[min(i, j)] < 0.05:
                partner_idx = j
                break

        span_notes = {}
        if partner_idx is not None:
            m_partner, _ = mode_spatial_maps(partner_idx)
            basis = np.stack([m_up.ravel(), m_partner.ravel()], axis=1)
            for name, transformed in transforms.items():
                coeffs, *_ = np.linalg.lstsq(basis, transformed.ravel(), rcond=None)
                recon = basis @ coeffs
                span_notes[name] = np.linalg.norm(recon) / (np.linalg.norm(transformed.ravel()) + 1e-30)

        print(f"  Mode {i}:")
        for name, val in overlaps.items():
            note = f", within-pair-span fraction={span_notes[name]:.3f}" if name in span_notes else ""
            print(f"    |overlap after {name}| = {val:.3f}{note}")




# ============================================================
# 18. Ground-truth validation of the inverse design: run REAL Tidy3D +
#     REAL LPA at recovered_d for a handful of validation samples. This is
#     the only step in the pipeline that doesn't route back through the
#     surrogate -- everywhere else, "does the design work" was checked by
#     asking the surrogate itself, which can't reveal the surrogate's own
#     blind spots. Only a fresh simulation at recovered_d can.
#     Uses whichever surrogate INVERSE_DESIGN_SURROGATE selected in step 16.
# ============================================================

# Prioritise degeneracy-flagged samples -- that's exactly where "surrogate
# says it's fine" and "diameters look very different from the true ones"
# coexist, so it's the most informative place to check against reality.
# Also grab the worst non-degenerate case as a control (a case where we'd
# expect real vs. surrogate error to already roughly agree).
N_TO_VERIFY = 4
degenerate_indices = np.where(degenerate_flag)[0]
non_degenerate_indices = np.where(~degenerate_flag)[0]

verify_local_idx = list(degenerate_indices[:max(0, N_TO_VERIFY - 1)])
if non_degenerate_indices.size > 0:
    worst_non_degen = non_degenerate_indices[np.argmax(mean_pct_err_per_sample[non_degenerate_indices])]
    verify_local_idx.append(int(worst_non_degen))
verify_local_idx = sorted(set(verify_local_idx))[:N_TO_VERIFY]

print(f"\nRunning ground-truth FDTD+LPA check on {len(verify_local_idx)} recovered designs "
      f"(val sample indices: {[val_idx[i] for i in verify_local_idx]})")

# --- 18a. Submit one small Tidy3D batch at the recovered diameters ---
recovered_diams_um = {
    f"recovered_{val_idx[i]:03d}": tuple(recovered_d_all[i] / 1000.0)  # nm -> um
    for i in verify_local_idx
}
verify_sims = {name: build_sim(d) for name, d in recovered_diams_um.items()}

sample_key = list(verify_sims.keys())[0]
sample_job = web.Job(simulation=verify_sims[sample_key], task_name="verify_cost_proxy")
single_cost = web.estimate_cost(sample_job.task_id)
total_cost = single_cost * len(verify_sims)
print(f"Verification batch estimated cost: {total_cost:.4f} FlexCredits ({len(verify_sims)} sims)")

cost_limit = 0.03 * len(verify_sims)
if total_cost > cost_limit:
    raise ValueError(f"ABORTING verification batch: estimated cost {total_cost:.4f} "
                      f"exceeds safety threshold {cost_limit:.4f}")

VERIFY_DATA_DIR = "verify_inverse_design_data"
verify_batch = web.Batch(simulations=verify_sims, verbose=True)
verify_batch_data = verify_batch.run(path_dir=VERIFY_DATA_DIR)

# --- 18b. Process the real FDTD output exactly like step 1 ---
# Crop each field to the LPA-covered bounds, same as the training-set fields
# in part 5 -- otherwise the outermost ring of Tidy3D pixels (which falls
# outside the LPA grid) leaves the raw field one pixel wider per side than
# the cropped x_coords_up/y_coords_up used to build ref_up/ref_down below.
def load_tidy_field(sim_data):
    ex_up = sim_data["field_up"].Ex.values[:, :, 0, 0]
    ex_down = sim_data["field_down"].Ex.values[:, :, 0, 0]
    x_up_raw = sim_data["field_up"].Ex.coords['x'].values
    y_up_raw = sim_data["field_up"].Ex.coords['y'].values
    x_down_raw = sim_data["field_down"].Ex.coords['x'].values
    y_down_raw = sim_data["field_down"].Ex.coords['y'].values
    corr = np.exp(-1j * (k_sub * z_source_to_interface + np.pi / 2))
    ex_up = ex_up * corr
    ex_down = ex_down * corr
    _, _, ex_up = crop_to_bounds(x_up_raw, y_up_raw, ex_up[None])
    _, _, ex_down = crop_to_bounds(x_down_raw, y_down_raw, ex_down[None])
    return ex_up[0], ex_down[0]

verify_tidy_fields = {}
for name in verify_sims:
    sim_data = verify_batch_data[name]
    verify_tidy_fields[name] = load_tidy_field(sim_data)

# --- 18c. Run the real (fixed) LPA pipeline at the same recovered diameters ---
batched_solver_verify = build_isolated_pillar_solver()
verify_lpa_fields = {}
for i, name in zip(verify_local_idx, verify_sims):
    d_nm_row = jnp.asarray(recovered_d_all[i])
    t_row, r_row, _, _ = batched_solver_verify(d_nm_row)
    trans_field, X_nm_v, Y_nm_v, dx_v, dy_v = build_stairstep_field(d_nm_row, t_row)
    refl_field, _, _, _, _ = build_stairstep_field(d_nm_row, r_row)
    up_f, down_f = propagate_to_monitors(trans_field, refl_field, dx_v, dy_v)
    # Keep this sample's OWN grid alongside its fields -- do not assume it
    # matches the cached lpa_x_um/lpa_y_um from the original npz.
    verify_lpa_fields[name] = (
        np.asarray(up_f), np.asarray(down_f),
        np.asarray(X_nm_v[:, 0]) / 1000.0, np.asarray(Y_nm_v[0, :]) / 1000.0,  # nm -> um
    )

# --- 18d. Regrid using each sample's own grid, apply the SAME alpha from
#     step 3 (no refitting), build the real residual, compare vs. target ---
print(f"\n{'ValSample':>10} {'RealResid':>11} {'SurrResid':>11} {'DiamErr%':>10}  Note")
for i in verify_local_idx:
    name = f"recovered_{val_idx[i]:03d}"
    tidy_up, tidy_down = verify_tidy_fields[name]
    lpa_up_raw, lpa_down_raw, x_um_v, y_um_v = verify_lpa_fields[name]

    ref_up = regrid_complex_to(lpa_up_raw, x_um_v, y_um_v, x_coords_up, y_coords_up) * alpha_up
    ref_down = regrid_complex_to(lpa_down_raw, x_um_v, y_um_v, x_coords_down, y_coords_down) * alpha_down

    real_resid_up = tidy_up - ref_up
    real_resid_down = tidy_down - ref_down

    real_resid_flat = np.concatenate([real_resid_up.ravel(), real_resid_down.ravel()])
    real_field_rel_resid = np.linalg.norm(real_resid_flat - field_matrix_val[i]) / ref_norm[i]

    note = "<- possible degeneracy" if degenerate_flag[i] else "(control: worst non-degenerate)"
    print(f"{val_idx[i]:>10} {real_field_rel_resid:>11.4f} {field_relative_resid_all[i]:>11.4f} "
          f"{mean_pct_err_per_sample[i]:>10.2f}  {note}")
