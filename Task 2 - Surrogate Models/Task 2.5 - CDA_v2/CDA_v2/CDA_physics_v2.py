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
    same resonance t(d) does. NOT in absolute physical units. Used as-is
    for BOTH the x- and y-channel self-response (isotropic polarizability:
    circular pillar, normal incidence)."""
    d = np.asarray(diams_nm, dtype=float)
    return t_of_d_fn(d) - t_of_d_fn(np.full_like(d, d_min))


def _dipole_field_terms(dx, dy, dz, wl_um):
    """Shared scaffold for green_xx/green_xy: (r, nx, ny, k, prefactor),
    where r=sqrt(dx^2+dy^2+dz^2), nx=dx/r, ny=dy/r, k=2*pi/wl_um, and
    prefactor=e^{ikr}/(4*pi*eps0)."""
    r = np.sqrt(dx**2 + dy**2 + dz**2)
    nx = dx / r
    ny = dy / r
    k = 2 * np.pi / wl_um
    prefactor = np.exp(1j * k * r) / (4 * np.pi * EPS0_PROXY)
    return r, nx, ny, k, prefactor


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
    (green_xy is not -- see its docstring). G_yy(dx,dy,dz) is exactly
    green_xx(dy,dx,dz): swapping the arguments swaps which axis's n^2
    appears, and r is unchanged.

    Sign checked against Tidy3D's own documented time convention
    (e^{-i*omega*t}) and its loss-sign FAQ; both agree with what's coded
    here.

    r=0 (dz=0 with (dx,dy) on a pillar or one of its images) divides by
    zero; never hit here: the lattice sum filters r>1e-9 and propagation
    uses dz>0.
    """
    r, nx, _ny, k, prefactor = _dipole_field_terms(dx, dy, dz, wl_um)
    near_intermediate = (3 * nx**2 - 1) * (1 / r**3 - 1j * k / r**2)
    if near_field_only:
        return prefactor * near_intermediate
    else:
        far = k**2 * (1 - nx**2) / r
        return prefactor * (near_intermediate + far)


def green_xy(dx, dy, wl_um, dz=0.0, near_field_only=True):
    """Scalar Green's-function coupling coefficient G_xy(r): the x-component
    of the field at 3D displacement (dx, dy, dz) radiated by a unit
    y-oriented point dipole at the origin. dx, dy, dz may be arrays
    (broadcast together). G_yx == G_xy exactly, so there is no green_yx.

        G_xy(r) = e^{ikr}/(4 pi eps0) * nx*ny * { 3*(1/r^3 - ik/r^2) - k^2/r }

    where r = sqrt(dx^2+dy^2+dz^2), nx = dx/r, ny = dy/r: the a=x, b=y case
    of the dyadic Green's function, of which green_xx is the a=b=x case.
    near_field_only=True drops the far (-k^2/r) term, as in green_xx.

    Proportional to nx*ny, so ODD under a sign flip of dx or dy alone and
    even when both flip: mx/my augmentation needs a sign flip on p_y (see
    dipole_mirror_signs()). Exactly zero whenever dx=0 or dy=0.

    Same zero-distance caveat as green_xx.
    """
    r, nx, ny, k, prefactor = _dipole_field_terms(dx, dy, dz, wl_um)
    near_intermediate = nx * ny * 3 * (1 / r**3 - 1j * k / r**2)
    if near_field_only:
        return prefactor * near_intermediate
    else:
        far = -(k**2) * nx * ny / r
        return prefactor * (near_intermediate + far)


def _lattice_image_offsets_um(n_rings, lattice_um=LATTICE_PERIOD_UM):
    """((2*n_rings+1)^2, 2) array of (m*L, n*L) image-displacement vectors."""
    m = np.arange(-n_rings, n_rings + 1)
    Mx, My = np.meshgrid(m, m, indexing="ij")
    return np.stack([Mx.ravel(), My.ravel()], axis=-1) * lattice_um


def _green_lattice_sum(green_fn, base_dx, base_dy, wl_um, n_rings, base_dz, near_field_only):
    """Shared body for green_xx_lattice_sum/green_xy_lattice_sum: sum
    green_fn (green_xx or green_xy) over every periodic image of the
    lattice, truncated at +-n_rings copies of the supercell. near_field_only
    is applied UNIFORMLY across every contributing image, including the
    un-shifted (0,0) direct term. Skips only the exact zero-distance term
    (the true self-point, for base_dx=base_dy=base_dz=0 -- never reached for
    off-diagonal pairs, since no in-cell displacement here is an exact
    multiple of the lattice period).

    base_dz: out-of-plane separation, the same for every image copy
    (periodicity is only in x, y)."""
    offsets = _lattice_image_offsets_um(n_rings)
    dx = base_dx + offsets[:, 0]
    dy = base_dy + offsets[:, 1]
    r = np.sqrt(dx**2 + dy**2 + base_dz**2)
    keep = r > 1e-9
    return green_fn(dx[keep], dy[keep], wl_um, dz=base_dz, near_field_only=near_field_only).sum()


def green_xx_lattice_sum(base_dx, base_dy, wl_um, n_rings=N_RINGS, base_dz=0.0,
                          near_field_only=True):
    """Lattice sum of green_xx (see _green_lattice_sum()). G_yy's lattice
    sum is green_xx_lattice_sum(base_dy, base_dx, ...), since the lattice
    is square."""
    return _green_lattice_sum(green_xx, base_dx, base_dy, wl_um, n_rings, base_dz, near_field_only)


def green_xy_lattice_sum(base_dx, base_dy, wl_um, n_rings=N_RINGS, base_dz=0.0,
                          near_field_only=True):
    """Lattice sum of green_xy (see _green_lattice_sum()). Exactly zero (up
    to floating-point/truncation noise) for the self term and for any
    axis-aligned base displacement: mirror-image pairs of images cancel."""
    return _green_lattice_sum(green_xy, base_dx, base_dy, wl_um, n_rings, base_dz, near_field_only)


def check_lattice_sum_convergence(wl_um, positions_um=PILLAR_POS_UM,
                                   rings_to_test=(4, 8, 16, 32, 64, 128, 256),
                                   near_field_only=True):
    """Prints the running lattice-sum total at increasing truncation radii,
    for the self-term and a representative near-degenerate off-diagonal
    pair (pillar 0 <-> pillar 6, whose nearest image lands at exactly one
    pitch from pillar 0). Call this before trusting any fixed n_rings.
    G_xx only; G_xy has the same 1/r^3, 1/r^2, 1/r structure."""
    disp06 = positions_um[0] - positions_um[6]
    print(f"Lattice-sum convergence check (near_field_only={near_field_only}, "
          f"wl_um={wl_um}, lattice_period_um={LATTICE_PERIOD_UM}):")
    print(f"  {'n_rings':>8}  {'self (any pillar)':>28}  {'pair (0,6)':>28}")
    for n in rings_to_test:
        self_val = green_xx_lattice_sum(0.0, 0.0, wl_um, n, near_field_only=near_field_only)
        pair_val = green_xx_lattice_sum(disp06[0], disp06[1], wl_um, n, near_field_only=near_field_only)
        print(f"  {n:8d}  {self_val!s:>28}  {pair_val!s:>28}")


_XY_SWAP_PERM = np.array([3 * (k % 3) + (k // 3) for k in range(9)])
# Position-swap permutation: pos[k] = [offsets[k//3], offsets[k%3]], so with
# k=3a+b, pos[_XY_SWAP_PERM[k]] = [offsets[b], offsets[a]] = pos[k] with x,y
# swapped. Lets coupling_matrix_um get Gyy by reindexing Gxx.


def coupling_matrix_um(wl_um, positions_um=PILLAR_POS_UM, n_rings=N_RINGS,
                        include_self_image=True, near_field_only=True):
    """(Gxx, Gxy, Gyy): three (9, 9) matrices of the periodic lattice sum
    of G_xx, G_xy, G_yy(r_i - r_j) for every pillar pair. Gyx is not built
    (G_yx == G_xy). The diagonal self-image term is gated behind
    include_self_image for all three. Depends only on geometry, never on
    the diameters: solve_dipoles_batch() builds it once per call and shares
    it across every sample in the batch.

    Gxx and Gxy are symmetric in (i, j) (both even under (dx,dy) ->
    (-dx,-dy), checked in __main__), so only i<j pairs are lattice-summed;
    Gyy is Gxx reindexed by _XY_SWAP_PERM. That is 36 pairs x 2 matrices
    instead of 72 pairs x 3."""
    Gxx = np.zeros((9, 9), dtype=complex)
    Gxy = np.zeros((9, 9), dtype=complex)

    if include_self_image:
        self_xx = green_xx_lattice_sum(0.0, 0.0, wl_um, n_rings, near_field_only=near_field_only)
        self_xy = green_xy_lattice_sum(0.0, 0.0, wl_um, n_rings, near_field_only=near_field_only)
    else:
        self_xx = self_xy = 0.0 + 0.0j

    for i in range(9):
        Gxx[i, i], Gxy[i, i] = self_xx, self_xy
        for j in range(i + 1, 9):
            disp = positions_um[i] - positions_um[j]
            gxx_val = green_xx_lattice_sum(disp[0], disp[1], wl_um, n_rings,
                                            near_field_only=near_field_only)
            gxy_val = green_xy_lattice_sum(disp[0], disp[1], wl_um, n_rings,
                                            near_field_only=near_field_only)
            Gxx[i, j] = Gxx[j, i] = gxx_val
            Gxy[i, j] = Gxy[j, i] = gxy_val

    if positions_um is PILLAR_POS_UM or np.array_equal(positions_um, PILLAR_POS_UM):
        Gyy = Gxx[np.ix_(_XY_SWAP_PERM, _XY_SWAP_PERM)]
    else:
        # _XY_SWAP_PERM's reindexing trick assumes PILLAR_POS_UM's own
        # pos[k]=[offsets[k//3],offsets[k%3]] layout -- fall back to a
        # direct (still i<=j-mirrored) computation for any other
        # positions_um rather than silently misapplying it.
        Gyy = np.zeros((9, 9), dtype=complex)
        self_yy = self_xx  # G_yy(0,0,...) == G_xx(0,0,...): swapping dx,dy at (0,0) is a no-op
        for i in range(9):
            Gyy[i, i] = self_yy
            for j in range(i + 1, 9):
                disp = positions_um[i] - positions_um[j]
                gyy_val = green_xx_lattice_sum(disp[1], disp[0], wl_um, n_rings,
                                                near_field_only=near_field_only)
                Gyy[i, j] = Gyy[j, i] = gyy_val
    return Gxx, Gxy, Gyy


def solve_dipoles_batch(diams_nm_matrix, t_of_d_fn, wl_um, d_min=70.0, e_inc=1.0,
                         n_rings=N_RINGS, include_self_image=True, near_field_only=True):
    """(n, 9) diameters -> (n, 18) complex dipole-moment components,
    [p_x_1..9, p_y_1..9] per sample. The 18x18 block matrix
    [[Gxx,Gxy],[Gxy,Gyy]] is built once and shared by every sample; the
    batched linalg.solve scales to large augmented training sets. alpha_i
    (isotropic) is used for both the x- and y-rows of pillar i. b is
    x-driven only (E_inc has no y-component), so any nonzero p_y comes
    from G_xy coupling. b is passed as (n, 18, 1): a plain (n, 18) b is
    read by np.linalg.solve as one (n, 18) matrix and fails whenever n != 18."""
    Gxx, Gxy, Gyy = coupling_matrix_um(wl_um, n_rings=n_rings, include_self_image=include_self_image,
                                        near_field_only=near_field_only)
    G_full = np.block([[Gxx, Gxy], [Gxy, Gyy]])                  # (18, 18); Gyx == Gxy
    alpha_all = alpha_proxy(diams_nm_matrix, t_of_d_fn, d_min)   # (n, 9) complex
    alpha_18 = np.concatenate([alpha_all, alpha_all], axis=1)    # (n, 18) -- same alpha_i for x/y rows
    A = EPS0_PROXY * alpha_18[:, :, None] * G_full[None, :, :]   # (n, 18, 18)
    b = np.zeros_like(alpha_18)
    b[:, :9] = EPS0_PROXY * alpha_all * e_inc                    # x-rows only; y-rows stay 0
    eye = np.eye(18)[None, :, :]
    return np.linalg.solve(eye - A, b[:, :, None])[:, :, 0]      # -> (n, 18)


def cda_features(diams_nm_matrix, t_of_d_fn, wl_um, d_min=70.0, e_inc=1.0,
                  n_rings=N_RINGS, include_self_image=True, near_field_only=True):
    """(n, 9) diameters -> (n, 36) real features
    [Re p_x_1..9, Re p_y_1..9, Im p_x_1..9, Im p_y_1..9].
    Works directly on already-permuted (augmented) diameter matrices: it
    re-solves, so the result is exact. Only relating it to a previously
    computed p without re-solving needs the p_y sign from
    dipole_mirror_signs()."""
    p = solve_dipoles_batch(diams_nm_matrix, t_of_d_fn, wl_um, d_min, e_inc,
                             n_rings=n_rings, include_self_image=include_self_image,
                             near_field_only=near_field_only)
    return np.hstack([p.real, p.imag])


def dipole_mirror_signs(point_op):
    """For a D2 point-group element `point_op` ('e', 'mx', 'my', or 'c2',
    matching XGB.py's diam_perm() naming), returns (sign_x, sign_y): given
    p already computed for diameters d, and pi the position-relabeling
    permutation diam_perm(point_op) induces, the dipole moments for the
    permuted diameters d[pi] are EXACTLY
        p_x_permuted == sign_x * p_x[pi],   p_y_permuted == sign_y * p_y[pi]
    -- i.e. relabel by pi, then multiply by this function's sign. This
    table is (1, 1) for 'e'/'c2' and (1, -1) for 'mx'/'my': G_xx/G_yy are
    even under a single-axis flip, G_xy is odd (and even under c2).
    Checked numerically in __main__'s "Augmentation-parity check".

    Not needed for a fresh solve on permuted diameters, which is already
    exact; only for relating back to a previously computed p without
    re-solving (an equivariance self-test or a relabel-only shortcut)."""
    return (1, -1) if point_op in ("mx", "my") else (1, 1)


def propagation_kernel(x_um, y_um, wl_um, dz_um=DZ_MONITOR_UM, n_rings=64,
                        near_field_only=True):
    """1D x_um (Nx,), 1D y_um (Ny,) -> (kernel_xx, kernel_xy), each a
    (9, Nx, Ny) complex kernel: kernel_xx[i] is the lattice-summed E_x at
    every (x,y) grid point due to a UNIT x-oriented dipole at pillar i;
    kernel_xy[i] is the lattice-summed E_x due to a UNIT y-oriented dipole
    at pillar i (via G_yx == G_xy, which holds at any dz). Both at
    out-of-plane height dz_um above the pillar plane (default
    DZ_MONITOR_UM = 0.59 um, the real Tidy3D up-monitor height).

    Geometry only (never depends on the diameters), so it is built once
    and reused for every sample by field_at_points().

    Same lattice sum as coupling_matrix_um (images of all 9 pillars), but
    over the whole grid: loops over the 9 pillars and broadcasts over
    (Nx, Ny, n_images), instead of calling green_xx_lattice_sum() /
    green_xy_lattice_sum(), which take one displacement at a time.

    n_rings defaults to 64, not N_RINGS=256, to save memory (~1.2 GB per
    pillar per kernel on a 68x68 grid). At dz_um=0.59 and wl_um=0.49355 the
    sum changes by ~0.01% between n_rings=64 and 256 (G_xx only); re-run
    check_field_lattice_sum_convergence() at a new wavelength or dz_um.
    """
    offsets = _lattice_image_offsets_um(n_rings)  # (n_images, 2)
    X, Y = np.meshgrid(np.asarray(x_um, dtype=float),
                        np.asarray(y_um, dtype=float), indexing="ij")  # (Nx, Ny)
    kernel_xx = np.empty((9,) + X.shape, dtype=complex)
    kernel_xy = np.empty((9,) + X.shape, dtype=complex)
    for i in range(9):
        dx = (X - PILLAR_POS_UM[i, 0])[..., None] + offsets[:, 0]  # (Nx, Ny, n_images)
        dy = (Y - PILLAR_POS_UM[i, 1])[..., None] + offsets[:, 1]  # (Nx, Ny, n_images)
        kernel_xx[i] = green_xx(dx, dy, wl_um, dz=dz_um, near_field_only=near_field_only).sum(axis=-1)
        kernel_xy[i] = green_xy(dx, dy, wl_um, dz=dz_um, near_field_only=near_field_only).sum(axis=-1)
    return kernel_xx, kernel_xy


def field_at_points(p_batch, kernel):
    """(n, 18) complex dipole-moment components [p_x_1..9, p_y_1..9] (e.g.
    from solve_dipoles_batch, one row per sample) + (kernel_xx, kernel_xy)
    from propagation_kernel() -> (n, Nx, Ny) complex E_x field at every
    grid point, for every sample:
    field[s,x,y] = sum_i p_x[s,i]*kernel_xx[i,x,y] + sum_i p_y[s,i]*kernel_xy[i,x,y]."""
    kernel_xx, kernel_xy = kernel
    p_x, p_y = p_batch[:, :9], p_batch[:, 9:]
    return (np.einsum("si,ixy->sxy", p_x, kernel_xx)
            + np.einsum("si,ixy->sxy", p_y, kernel_xy))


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
    wavelength/dz_um. G_xx only, same as check_lattice_sum_convergence().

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
    up-monitor-only and has no use for it.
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
    px_uniform, py_uniform = p_uniform[:9], p_uniform[9:]
    uniform_ok = np.allclose(px_uniform, px_uniform[0])
    # Complex distance, not |p| spread, so a phase-only mismatch still shows.
    spread = 100 * np.max(np.abs(px_uniform - px_uniform[0])) / np.abs(px_uniform[0])
    print(f"  [{'PASS' if uniform_ok else 'WARN'}] all 9 p_x equal "
          f"(relative spread: {spread:.5f}%, full complex distance from pillar 0's value)")
    if not uniform_ok:
        print(f"    Not exact at finite n_rings -- expected residual truncation, not a bug, "
              f"as long as this stays small (sub-1%) and shrinks with larger n_rings.")
        all_ok = False

    # p_y must be exactly zero for a uniform-diameter array (y->-y mirror
    # symmetry). There's no nonzero p_y baseline to divide by, so it is
    # measured against |p_x|.
    py_scale = np.max(np.abs(py_uniform)) / np.abs(px_uniform[0])
    py_ok = py_scale < 1e-6
    print(f"  [{'PASS' if py_ok else 'WARN'}] all 9 p_y ~= 0 for uniform diameter "
          f"(max|p_y|/|p_x,0| = {py_scale:.2e})")
    all_ok = all_ok and py_ok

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

    print("\n=== Cross-polarization (G_xy) checks ===")
    gxy_self = green_xy_lattice_sum(0.0, 0.0, wl_um)
    gxy_axis_x = green_xy_lattice_sum(PITCH_UM, 0.0, wl_um)
    gxy_axis_y = green_xy_lattice_sum(0.0, PITCH_UM, wl_um)
    gxy_diag = green_xy_lattice_sum(PITCH_UM, PITCH_UM, wl_um)
    gxy_scale = np.abs(gxy_diag) if np.abs(gxy_diag) > 0 else 1.0
    cross_checks = {
        "G_xy self-term ~= 0 (image-pair cancellation)": np.abs(gxy_self) / gxy_scale < 1e-9,
        "G_xy(pitch, 0) ~= 0 (axis-aligned pair, x)": np.abs(gxy_axis_x) / gxy_scale < 1e-9,
        "G_xy(0, pitch) ~= 0 (axis-aligned pair, y)": np.abs(gxy_axis_y) / gxy_scale < 1e-9,
        "G_xy(pitch, pitch) != 0 (diagonal pair, physically real)": np.abs(gxy_diag) / gxy_scale > 0.5,
        "G_xy antisymmetric under mx: G_xy(-dx,dy) == -G_xy(dx,dy)": np.isclose(
            green_xy_lattice_sum(-PITCH_UM, PITCH_UM, wl_um), -gxy_diag),
        "G_xy antisymmetric under my: G_xy(dx,-dy) == -G_xy(dx,dy)": np.isclose(
            green_xy_lattice_sum(PITCH_UM, -PITCH_UM, wl_um), -gxy_diag),
        "G_xy invariant under c2 (both flip): G_xy(-dx,-dy) == G_xy(dx,dy)": np.isclose(
            green_xy_lattice_sum(-PITCH_UM, -PITCH_UM, wl_um), gxy_diag),
    }
    for name, ok in cross_checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        all_ok = all_ok and ok

    print("\n=== Augmentation-parity check ===")
    # Build a diameter matrix, then its mx- and my-mirrored counterparts via
    # the same position-relabeling diam_perm-style augmentation would use.
    # pos[k] = [offsets[k//3], offsets[k%3]], so k//3 indexes x and k%3
    # indexes y: reshape to (sample, x_index, y_index) and flip axis 1 (mx)
    # or axis 2 (my). Both mirrors are checked, so a per-axis bug can't pass.
    d_random = np.random.default_rng(0).uniform(70, 170, size=(3, 9))
    d_grid = d_random.reshape(3, 3, 3)          # (sample, x_index, y_index)
    p_orig = solve_dipoles_batch(d_random, t_of_d, wl_um)
    px_orig, py_orig = p_orig[:, :9], p_orig[:, 9:]

    mirrors = {
        "mx": (d_grid[:, ::-1, :].reshape(3, 9), np.arange(9).reshape(3, 3)[::-1, :].reshape(9)),
        "my": (d_grid[:, :, ::-1].reshape(3, 9), np.arange(9).reshape(3, 3)[:, ::-1].reshape(9)),
    }
    for mirror_name, (d_mirrored, perm) in mirrors.items():
        p_mirrored = solve_dipoles_batch(d_mirrored, t_of_d, wl_um)
        px_mirrored, py_mirrored = p_mirrored[:, :9], p_mirrored[:, 9:]

        # p_x: plain relabeling holds.
        px_relabel_ok = np.allclose(px_mirrored, px_orig[:, perm], rtol=1e-3, atol=1e-8)
        # p_y: plain relabeling should FAIL, but relabel-and-negate should hold.
        py_relabel_ok = np.allclose(py_mirrored, py_orig[:, perm], rtol=1e-3, atol=1e-8)
        py_negate_ok = np.allclose(py_mirrored, -py_orig[:, perm], rtol=1e-3, atol=1e-8)
        print(f"  [{'PASS' if px_relabel_ok else 'FAIL'}] p_x under {mirror_name} == plain relabel of original p_x")
        print(f"  [{'PASS (expected)' if not py_relabel_ok else 'UNEXPECTED PASS'}] "
              f"p_y under {mirror_name} == plain relabel of original p_y (should FAIL)")
        print(f"  [{'PASS' if py_negate_ok else 'FAIL'}] p_y under {mirror_name} == -1 * relabel of original p_y "
              f"(the actually-correct augmentation rule)")
        all_ok = all_ok and px_relabel_ok and py_negate_ok

    print("\n=== Batch solve + self-image ablation ===")
    print(f"  3 random samples -> shape {p_orig.shape}, "
          f"|p| range [{np.abs(p_orig).min():.4f}, {np.abs(p_orig).max():.4f}]")
    p_random_noself = solve_dipoles_batch(d_random, t_of_d, wl_um, include_self_image=False)
    rel_diff = np.linalg.norm(p_orig - p_random_noself) / np.linalg.norm(p_orig)
    print(f"  self-image term changes |p| by {100*rel_diff:.2f}% relative to no-self-image "
          f"(significant for LPA+CDA, none for CDA alone)")

    print("\n=== Field-at-monitor-grid propagation (Step 3) ===")
    check_field_lattice_sum_convergence(wl_um)
    demo_grid_um = np.linspace(-LATTICE_PERIOD_UM / 2, LATTICE_PERIOD_UM / 2, 15)
    kernel = propagation_kernel(demo_grid_um, demo_grid_um, wl_um)
    field = field_at_points(p_orig, kernel)
    print(f"  field_at_points on a {field.shape} grid (dz_um={DZ_MONITOR_UM:.3f}), "
          f"batched over {p_orig.shape[0]} samples using one shared kernel: "
          f"|field| range [{np.abs(field).min():.4g}, {np.abs(field).max():.4g}]")

    print(f"\n{'All checks passed cleanly.' if all_ok else 'Ran to completion; see WARN/FAIL lines above.'}")
