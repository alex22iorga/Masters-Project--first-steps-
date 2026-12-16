import os
import numpy as np

PILLAR_ORDER_TRANSPOSED = True  # must match the rest of the pipeline
PITCH_UM = 0.225                 # must match Tidy3D.py's `pitch`
N_ARRAY = 3
LATTICE_PERIOD_UM = N_ARRAY * PITCH_UM  # true supercell period Tidy3D tiles (0.675 um)

PILLAR_HEIGHT_UM = 0.680       # must match Tidy3D.py's `h`
Z_MONITOR_OFFSET_UM = 0.25     # must match Tidy3D.py's `z_field_offset_up`
DZ_MONITOR_UM = Z_MONITOR_OFFSET_UM + PILLAR_HEIGHT_UM / 2  # monitor - pillar-center, 0.59 um

# Confirmed stable by n_rings~32-64 once near_field_only removed the
# divergent piece; 256 costs nothing meaningfully more and
# further shrinks the small residual truncation asymmetry.
N_RINGS = 256

EPS0_PROXY = 1.0  # free overall constant -- alpha is a proxy, not absolute;
                   # kept explicit so "this still needs calibration" stays visible.


def _pos(k):
    r, c = k // 3, k % 3
    return (c, r) if PILLAR_ORDER_TRANSPOSED else (r, c)


def pillar_positions_um():
    """(9, 2) array of (x, y) pillar-center positions in um, matching
    Tidy3D.py's build_sim convention exactly."""
    offsets = (np.arange(N_ARRAY) - (N_ARRAY - 1) / 2) * PITCH_UM
    pos = np.empty((9, 2))
    for k in range(9):
        r, c = _pos(k)
        pos[k] = [offsets[c], offsets[r]]
    return pos


PILLAR_POS_UM = pillar_positions_um()


def alpha_proxy(diams_nm, t_of_d_fn, d_min=70.0):
    """(n, 9) or (9,) diameters -> polarizability proxy, same shape.
    t(d) - t(d_min): vanishes at the smallest sampled diameter, tracks the
    same resonance t(d) does. NOT in absolute physical units."""
    d = np.asarray(diams_nm, dtype=float)
    return t_of_d_fn(d) - t_of_d_fn(np.full_like(d, d_min))


def green_xx(dx, dy, wl_um, dz=0.0, near_field_only=True):
    """Scalar Green's-function coupling coefficient G_xx(r): the x-component
    of the field at 3D displacement (dx, dy, dz) radiated by a unit
    x-oriented point dipole at the origin. dx, dy, dz may be arrays
    (broadcast together).

        G_xx(r) = e^{ikr}/(4 pi eps0) * { k^2*(1-nx^2)/r
                                           + (3*nx^2 - 1)*(1/r^3 - ik/r^2) }

    where r = sqrt(dx^2+dy^2+dz^2), nx = dx/r. dz=0 for pillar-pillar
    coupling; propagation_kernel() uses dz=DZ_MONITOR_UM (0.59 um) to reach
    the monitor. With dz=0, (1-nx^2) = ny^2, giving the usual in-plane
    far term k^2*ny^2/r.

    near_field_only=True drops the far term, leaving only the near+intermediate term.

    Depends only on nx^2 (and, through r, on dy^2/dz^2 symmetrically), so
    it is exactly invariant under independent sign flips of dx, dy, or dz
    -- this is what makes augmentation "just work" with no extra glue.

    Sign checked against Tidy3D's own documented time convention
    (e^{-i*omega*t}) and its loss-sign FAQ; both agree with what's coded
    here.

    r=0 (dz=0 with (dx,dy) on a pillar or one of its images) divides by
    zero; never hit here: the lattice sum filters r>1e-9 and propagation
    uses dz>0.
    """
    r = np.sqrt(dx**2 + dy**2 + dz**2)
    nx = dx / r
    k = 2 * np.pi / wl_um
    prefactor = np.exp(1j * k * r) / (4 * np.pi * EPS0_PROXY)
    near_intermediate = (3 * nx**2 - 1) * (1 / r**3 - 1j * k / r**2)
    if near_field_only:
        return prefactor * near_intermediate
    else:
        far = k**2 * (1 - nx**2) / r
        return prefactor * (near_intermediate + far)


def _lattice_image_offsets_um(n_rings, lattice_um=LATTICE_PERIOD_UM):
    """((2*n_rings+1)^2, 2) array of (m*L, n*L) image-displacement vectors."""
    m = np.arange(-n_rings, n_rings + 1)
    Mx, My = np.meshgrid(m, m, indexing="ij")
    return np.stack([Mx.ravel(), My.ravel()], axis=-1) * lattice_um


def green_xx_lattice_sum(base_dx, base_dy, wl_um, n_rings=N_RINGS, base_dz=0.0,
                          near_field_only=True):
    """Sum green_xx over every periodic image of the lattice, truncated at
    +-n_rings copies of the supercell. near_field_only is applied
    UNIFORMLY across every contributing image, including the un-shifted
    (0,0) direct term. Skips only the exact zero-distance term (the true
    self-point, for base_dx=base_dy=base_dz=0 -- never reached for
    off-diagonal pairs, since no in-cell displacement here is an exact
    multiple of the lattice period).

    base_dz: out-of-plane separation, the same for every image copy
    (periodicity is only in x, y)."""
    offsets = _lattice_image_offsets_um(n_rings)
    dx = base_dx + offsets[:, 0]
    dy = base_dy + offsets[:, 1]
    r = np.sqrt(dx**2 + dy**2 + base_dz**2)
    keep = r > 1e-9
    return green_xx(dx[keep], dy[keep], wl_um, dz=base_dz, near_field_only=near_field_only).sum()


def check_lattice_sum_convergence(wl_um, positions_um=PILLAR_POS_UM,
                                   rings_to_test=(4, 8, 16, 32, 64, 128, 256),
                                   near_field_only=True):
    """Prints the running lattice-sum total at increasing truncation radii,
    for the self-term and a representative near-degenerate off-diagonal
    pair (pillar 0 <-> pillar 6, whose nearest image lands at exactly one
    pitch from pillar 0). Call this before trusting any fixed n_rings."""
    disp06 = positions_um[0] - positions_um[6]
    print(f"Lattice-sum convergence check (near_field_only={near_field_only}, "
          f"wl_um={wl_um}, lattice_period_um={LATTICE_PERIOD_UM}):")
    print(f"  {'n_rings':>8}  {'self (any pillar)':>28}  {'pair (0,6)':>28}")
    for n in rings_to_test:
        self_val = green_xx_lattice_sum(0.0, 0.0, wl_um, n, near_field_only=near_field_only)
        pair_val = green_xx_lattice_sum(disp06[0], disp06[1], wl_um, n, near_field_only=near_field_only)
        print(f"  {n:8d}  {self_val!s:>28}  {pair_val!s:>28}")


def coupling_matrix_um(wl_um, positions_um=PILLAR_POS_UM, n_rings=N_RINGS,
                        include_self_image=True, near_field_only=True):
    """(9, 9) matrix of the periodic lattice sum of G_xx(r_i - r_j), for
    every pillar pair. The diagonal self-image term is gated behind
    include_self_image. Depends only on geometry, never on the diameters:
    solve_dipoles_batch() builds it once per call and shares it across
    every sample in the batch."""
    G = np.zeros((9, 9), dtype=complex)
    self_term = (green_xx_lattice_sum(0.0, 0.0, wl_um, n_rings, near_field_only=near_field_only)
                 if include_self_image else 0.0 + 0.0j)
    for i in range(9):
        for j in range(9):
            if i == j:
                G[i, j] = self_term
            else:
                disp = positions_um[i] - positions_um[j]
                G[i, j] = green_xx_lattice_sum(disp[0], disp[1], wl_um, n_rings,
                                                near_field_only=near_field_only)
    return G


def solve_dipoles_batch(diams_nm_matrix, t_of_d_fn, wl_um, d_min=70.0, e_inc=1.0,
                         n_rings=N_RINGS, include_self_image=True, near_field_only=True):
    """(n, 9) diameters -> (n, 9) complex dipole moments. G is built once
    and shared by every sample; the batched linalg.solve scales to large
    augmented training sets. b is passed as (n, 9, 1): a plain (n, 9) b is
    read by np.linalg.solve as one (n, 9) matrix and fails whenever n != 9."""
    G = coupling_matrix_um(wl_um, n_rings=n_rings, include_self_image=include_self_image,
                            near_field_only=near_field_only)
    alpha_all = alpha_proxy(diams_nm_matrix, t_of_d_fn, d_min)  # (n, 9) complex
    A = EPS0_PROXY * alpha_all[:, :, None] * G[None, :, :]      # (n, 9, 9)
    b = EPS0_PROXY * alpha_all * e_inc                          # (n, 9)
    eye = np.eye(9)[None, :, :]
    return np.linalg.solve(eye - A, b[:, :, None])[:, :, 0]     # -> (n, 9)


def cda_features(diams_nm_matrix, t_of_d_fn, wl_um, d_min=70.0, e_inc=1.0,
                  n_rings=N_RINGS, include_self_image=True, near_field_only=True):
    """(n, 9) diameters -> (n, 18) real features [Re p_1..9, Im p_1..9].
    Works directly on already-permuted (augmented) diameter matrices --
    no extra glue needed: G_xx is even in dx and dy (mirror flips) and
    the lattice is periodic (translations)."""
    p = solve_dipoles_batch(diams_nm_matrix, t_of_d_fn, wl_um, d_min, e_inc,
                             n_rings=n_rings, include_self_image=include_self_image,
                             near_field_only=near_field_only)
    return np.hstack([p.real, p.imag])


def propagation_kernel(x_um, y_um, wl_um, dz_um=DZ_MONITOR_UM, n_rings=64,
                        near_field_only=True):
    """1D x_um (Nx,), 1D y_um (Ny,) -> (9, Nx, Ny) complex kernel: kernel[i]
    is the lattice-summed field at every (x,y) grid point due to a UNIT
    x-oriented dipole at pillar i, at out-of-plane height dz_um above the
    pillar plane (default DZ_MONITOR_UM = 0.59 um, the real Tidy3D
    up-monitor height).

    Geometry only (never depends on the diameters), so it is built once
    and reused for every sample by field_at_points().

    Same lattice sum as coupling_matrix_um (images of all 9 pillars), but
    over the whole grid: loops over the 9 pillars and broadcasts over
    (Nx, Ny, n_images), instead of calling green_xx_lattice_sum(), which
    takes one displacement at a time.

    n_rings defaults to 64, not N_RINGS=256, to save memory (~1.2 GB per
    pillar on a 68x68 grid). At dz_um=0.59 and wl_um=0.49355 the sum changes
    by ~0.01% between n_rings=64 and 256; re-run
    check_field_lattice_sum_convergence() at a new wavelength or dz_um.
    """
    offsets = _lattice_image_offsets_um(n_rings)  # (n_images, 2)
    X, Y = np.meshgrid(np.asarray(x_um, dtype=float),
                        np.asarray(y_um, dtype=float), indexing="ij")  # (Nx, Ny)
    kernel = np.empty((9,) + X.shape, dtype=complex)
    for i in range(9):
        dx = (X - PILLAR_POS_UM[i, 0])[..., None] + offsets[:, 0]  # (Nx, Ny, n_images)
        dy = (Y - PILLAR_POS_UM[i, 1])[..., None] + offsets[:, 1]  # (Nx, Ny, n_images)
        kernel[i] = green_xx(dx, dy, wl_um, dz=dz_um, near_field_only=near_field_only).sum(axis=-1)
    return kernel


def field_at_points(p_batch, kernel):
    """(n, 9) complex dipole moments (e.g. from solve_dipoles_batch, one
    row per sample) + a (9, Nx, Ny) kernel from propagation_kernel() ->
    (n, Nx, Ny) complex E_x field at every grid point, for every sample:
    field[s,x,y] = sum_i p_batch[s,i] * kernel[i,x,y]."""
    return np.einsum("si,ixy->sxy", p_batch, kernel)


def check_field_lattice_sum_convergence(wl_um, dz_um=DZ_MONITOR_UM,
                                         point_um=(PITCH_UM / 2, PITCH_UM / 2),
                                         rings_to_test=(4, 8, 16, 32, 64, 128, 256),
                                         near_field_only=True):
    """Prints the running lattice-sum total (summed over all 9 pillars'
    images, unweighted -- i.e. as if every dipole moment were 1) at
    increasing truncation radii, for ONE representative monitor point, at
    the real out-of-plane offset dz_um. Mirrors
    check_lattice_sum_convergence() but at dz_um != 0 -- run this before
    trusting propagation_kernel()'s n_rings=64 default at a new
    wavelength/dz_um.

    point_um defaults to a point between pillars, not on one, so that
    dz_um=0.0 can also be passed without hitting r=0 at the center pillar."""
    x0, y0 = point_um
    print(f"Field lattice-sum convergence check (dz_um={dz_um}, wl_um={wl_um}, "
          f"point_um={point_um}, near_field_only={near_field_only}):")
    print(f"  {'n_rings':>8}  {'sum over 9 pillars (unweighted)':>36}")
    for n in rings_to_test:
        offsets = _lattice_image_offsets_um(n)
        total = 0.0 + 0.0j
        for i in range(9):
            dx = (x0 - PILLAR_POS_UM[i, 0]) + offsets[:, 0]
            dy = (y0 - PILLAR_POS_UM[i, 1]) + offsets[:, 1]
            total += green_xx(dx, dy, wl_um, dz=dz_um, near_field_only=near_field_only).sum()
        print(f"  {n:8d}  {total!s:>36}")


def load_real_t_of_d(d_min=70.0, d_max=170.0, n_grid=11, cache_file="t_of_d_cache.npz"):
    """Build the REAL t(d) used elsewhere in the pipeline. Mirrors XGB.py's
    own t(d) construction exactly (same d_min/d_max/n_grid, same cubic Re/Im
    interpolation) so alpha_proxy() here sees the same t(d) the rest of the
    pipeline (u_features(), fit_global_scale(), etc.) is actually built
    against, not a stand-in with different resonance behavior.

    Fast path (the common case): load the (t_grid, r_grid) XGB.py already
    cached to cache_file, if present and built with matching (n_grid,
    d_min, d_max) -- same validation XGB.py itself applies before trusting
    its cache. Needs neither jax nor LPA_Gaussian.py.

    Fallback: if the cache is missing or was built with different
    parameters, rebuild t_grid by calling LPA_Gaussian.py's
    build_isolated_pillar_solver() over d_grid_nm in chunks of 10, exactly
    as XGB.py's solve_t_r() does. Imported lazily here (pulls in jax and
    fmmax) since this path is only taken when the cache can't be used.

    r_grid (down-monitor reflectance) is loaded/computed as a side effect
    of matching XGB.py's cache format, then discarded -- this file is
    Ex-only / up-monitor-only and has no use for it.
    """
    d_grid_nm = np.linspace(d_min, d_max, n_grid)
    t_grid = None

    if os.path.exists(cache_file):
        c = np.load(cache_file)
        have_r = "r_grid" in c.files
        if (have_r and c["n"] == n_grid and np.isclose(c["d_min"], d_min)
                and np.isclose(c["d_max"], d_max)):
            t_grid = c["t_grid"]

    if t_grid is None:
        from LPA_Gaussian import build_isolated_pillar_solver
        solver = build_isolated_pillar_solver()
        chunk = 10  # matches XGB.py's SOLVER_CHUNK / LPA_Gaussian.py's own batch size
        ts = []
        for i in range(0, n_grid, chunk):
            t_c, _r_c, _T, _R = solver(np.asarray(d_grid_nm[i:i + chunk]))
            ts.append(np.asarray(t_c))
        t_grid = np.concatenate(ts)

    from scipy.interpolate import interp1d
    _t_re = interp1d(d_grid_nm, t_grid.real, kind="cubic")
    _t_im = interp1d(d_grid_nm, t_grid.imag, kind="cubic")

    def t_of_d(d_nm):
        d_nm = np.clip(d_nm, d_min, d_max)
        return _t_re(d_nm) + 1j * _t_im(d_nm)

    return t_of_d


if __name__ == "__main__":
    t_of_d = load_real_t_of_d()
    wl_um = 0.49355
    all_ok = True

    print("=== Lattice-sum convergence, near_field_only=True (the fix) ===")
    check_lattice_sum_convergence(wl_um, near_field_only=True)

    print("\n=== Uniform-diameter symmetry check ===")
    d_uniform = np.full((1, 9), 120.0)
    p_uniform = solve_dipoles_batch(d_uniform, t_of_d, wl_um)[0]
    uniform_ok = np.allclose(p_uniform, p_uniform[0])
    # Complex distance, not |p| spread, so a phase-only mismatch still shows.
    spread = 100 * np.max(np.abs(p_uniform - p_uniform[0])) / np.abs(p_uniform[0])
    print(f"  [{'PASS' if uniform_ok else 'WARN'}] all 9 dipole moments equal "
          f"(relative spread: {spread:.5f}%, full complex distance from pillar 0's value)")
    if not uniform_ok:
        print(f"    Not exact at finite n_rings -- expected residual truncation, not a bug, "
              f"as long as this stays small (sub-1%) and shrinks with larger n_rings.")
        all_ok = False

    print("\n=== Green's-function symmetry checks ===")
    checks = {
        "invariant to (dx,dy)->(-dx,dy) [mx]": np.isclose(
            green_xx_lattice_sum(PITCH_UM, 0.0, wl_um), green_xx_lattice_sum(-PITCH_UM, 0.0, wl_um)),
        "invariant to (dx,dy)->(dx,-dy) [my]": np.isclose(
            green_xx_lattice_sum(0.0, PITCH_UM, wl_um), green_xx_lattice_sum(0.0, -PITCH_UM, wl_um)),
        "horizontal neighbor != vertical neighbor (x-pol must break this)": not np.isclose(
            green_xx_lattice_sum(PITCH_UM, 0.0, wl_um), green_xx_lattice_sum(0.0, PITCH_UM, wl_um)),
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        all_ok = all_ok and ok

    print("\n=== Batch solve + self-image ablation ===")
    d_random = np.random.default_rng(0).uniform(70, 170, size=(3, 9))
    p_random = solve_dipoles_batch(d_random, t_of_d, wl_um)
    print(f"  3 random samples -> shape {p_random.shape}, "
          f"|p| range [{np.abs(p_random).min():.4f}, {np.abs(p_random).max():.4f}]")
    p_random_noself = solve_dipoles_batch(d_random, t_of_d, wl_um, include_self_image=False)
    rel_diff = np.linalg.norm(p_random - p_random_noself) / np.linalg.norm(p_random)
    print(f"  self-image term changes |p| by {100*rel_diff:.2f}% relative to no-self-image "
          f"(significant for LPA+CDA, none for CDA alone)")

    print("\n=== Field-at-monitor-grid propagation (Step 3) ===")
    check_field_lattice_sum_convergence(wl_um)
    demo_grid_um = np.linspace(-LATTICE_PERIOD_UM / 2, LATTICE_PERIOD_UM / 2, 15)
    kernel = propagation_kernel(demo_grid_um, demo_grid_um, wl_um)
    field = field_at_points(p_random, kernel)
    print(f"  field_at_points on a {field.shape} grid (dz_um={DZ_MONITOR_UM:.3f}), "
          f"batched over {p_random.shape[0]} samples using one shared kernel: "
          f"|field| range [{np.abs(field).min():.4g}, {np.abs(field).max():.4g}]")

    print(f"\n{'All checks passed cleanly.' if all_ok else 'Ran to completion; see WARN/FAIL lines above.'}")