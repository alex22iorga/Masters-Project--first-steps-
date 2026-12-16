import jax
import jax.numpy as jnp
from collections import deque

# must match the main script
n_array = 3
pitch = 225.0
wavelength = 493.55
up_monitor = 250.0
down_monitor = -400.0
n_sub = 1.4759


# ============================================================================
# Unchanged helpers (copied from the main script)
# ============================================================================
def generate_coordinates(Nx: int, Ny: int, dx: float, dy: float):
    x = jnp.arange(-Nx // 2, Nx // 2) * dx
    y = jnp.arange(-Ny // 2, Ny // 2) * dy
    X, Y = jnp.meshgrid(x, y, indexing='xy')
    fx = jnp.fft.fftfreq(Nx, d=dx)
    fy = jnp.fft.fftfreq(Ny, d=dy)
    FX, FY = jnp.meshgrid(fx, fy, indexing='xy')
    return x, y, X, Y, fx, fy, FX, FY


def angular_spectrum_propagate(field, FX, FY, z, wavelength):
    arg = 1.0 - (wavelength * FX) ** 2 - (wavelength * FY) ** 2
    propagating_mask = arg >= 0
    phase = 2.0 * jnp.pi * (jnp.abs(z) / wavelength) * jnp.sqrt(jnp.maximum(arg, 0.0))
    H = jnp.where(propagating_mask, jnp.exp(1j * phase), 0.0j)
    F_field = jnp.fft.fft2(field, norm="ortho")
    return jnp.fft.ifft2(F_field * H, norm="ortho")


def gaussian_rolloff_filter(field, FX, FY, sigma_real):
    sigma_f = 1.0 / (2.0 * jnp.pi * sigma_real)
    W = jnp.exp(-(FX ** 2 + FY ** 2) / (2.0 * sigma_f ** 2))
    F_field = jnp.fft.fft2(field, norm="ortho")
    return jnp.fft.ifft2(F_field * W, norm="ortho")


def check_nyquist(field, dx, dy, threshold=1e-6):
    I = jnp.abs(field) ** 2
    max_I = jnp.max(I)
    mask = I > (threshold * max_I)
    safe_abs = jnp.where(mask, jnp.abs(field), 1.0)
    V = jnp.where(mask, field / safe_abs, 0.0j)
    dphi_dx = jnp.angle(V[:, 1:] * jnp.conj(V[:, :-1]))
    dphi_dy = jnp.angle(V[1:, :] * jnp.conj(V[:-1, :]))
    mask_x = mask[:, 1:] & mask[:, :-1]
    mask_y = mask[1:, :] & mask[:-1, :]
    fx_local = jnp.where(mask_x, jnp.abs(dphi_dx) / (2.0 * jnp.pi * dx), 0.0)
    fy_local = jnp.where(mask_y, jnp.abs(dphi_dy) / (2.0 * jnp.pi * dy), 0.0)
    f_nyq_x, f_nyq_y = 1.0 / (2.0 * dx), 1.0 / (2.0 * dy)
    return max(float(jnp.max(fx_local)) / f_nyq_x, float(jnp.max(fy_local)) / f_nyq_y)


def build_stairstep_field(diameters_row_nm, row, pixels_per_pitch=128):
    """Unchanged except the parameter name `complex_field_row` -> `row`, since it now also
    carries real-valued (magnitude / unwrapped-phase) rows, not just complex t/r."""
    grid_size = n_array * pixels_per_pitch
    lattice_pitch = n_array * pitch
    dx = dy = lattice_pitch / grid_size
    coords = (jnp.arange(grid_size) + 0.5) * dx - lattice_pitch / 2
    X, Y = jnp.meshgrid(coords, coords, indexing="ij")
    idx_x = jnp.clip(jnp.floor((X + lattice_pitch / 2) / pitch).astype(int), 0, n_array - 1)
    idx_y = jnp.clip(jnp.floor((Y + lattice_pitch / 2) / pitch).astype(int), 0, n_array - 1)
    k = idx_x * n_array + idx_y
    return row[k], X, Y, dx, dy


# ============================================================================
# New: shortest-path phase unwrap over the tile adjacency graph
# ============================================================================
def wrap_to_pi(x):
    """Wrap an angle (radians) into (-pi, pi]."""
    return jnp.mod(x + jnp.pi, 2.0 * jnp.pi) - jnp.pi


def _bfs_parent_order(n):
    """Traversal order of the n x n tile grid, rooted at the center tile, as (child_k,
    parent_k) pairs. Pure Python over a STATIC n -- never touches a traced value -- so
    it's safe to bake into a jax.jit'd function; only the phase VALUES are traced."""
    root = (n // 2, n // 2)
    visited = {root}
    order = []
    q = deque([root])
    while q:
        cx, cy = q.popleft()
        for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + ddx, cy + ddy
            if 0 <= nx < n and 0 <= ny < n and (nx, ny) not in visited:
                visited.add((nx, ny))
                order.append((nx * n + ny, cx * n + cy))
                q.append((nx, ny))
    return root[0] * n + root[1], order


_ROOT_K, _BFS_ORDER = _bfs_parent_order(n_array)


def unwrap_tile_phases(complex_row):
    """Given the n_array**2 raw complex tile values, return their phases (radians) on a
    shared continuous branch. Starting from the center tile, each tile is assigned its
    neighbor's (already-unwrapped) phase plus the SHORTEST angular step to that tile's own
    wrapped phase -- so by construction every tree edge differs by <= pi, and a linear
    filter can cross it without cutting through the origin.

    Root choice doesn't matter: every valid unwrap of a given wrapped field differs from
    another only by a single global multiple of 2*pi added to every tile, which cancels
    out in exp(i * phase) at reconstruction time.
    """
    phi = jnp.angle(complex_row)
    out = [None] * (n_array * n_array)
    out[_ROOT_K] = phi[_ROOT_K]
    for child, parent in _BFS_ORDER:
        out[child] = out[parent] + wrap_to_pi(phi[child] - out[parent])
    return jnp.stack(out)


def loop_residues(complex_row, n=n_array):
    """Diagnostic, not required for the fix itself. For every elementary 2x2 block of
    tiles, sums the four shortest wrapped phase steps going around the loop. Should be ~0
    for every loop. A value near +-2*pi means that block has a genuine phase vortex --
    t/r sweeps ~300 degrees here, so it's plausible for an adversarial diameter draw, even
    if unlikely for typical LHS samples. No global unwrap can satisfy the shortest-path
    condition on all four edges of a vortex loop at once; unwrap_tile_phases will still
    pick a consistent branch, but one edge of that specific loop will keep a residual (much
    smaller than the original) version of the same artifact. Run this once on your real
    9-tile samples to confirm it's clean; if a loop comes back non-zero, treat that one
    boundary as data worth a closer look rather than assuming the fix is fully exact there.
    """
    phi = jnp.angle(complex_row)
    residues = []
    for ix in range(n - 1):
        for iy in range(n - 1):
            k00, k10 = ix * n + iy, (ix + 1) * n + iy
            k11, k01 = (ix + 1) * n + (iy + 1), ix * n + (iy + 1)
            loop = (wrap_to_pi(phi[k10] - phi[k00]) + wrap_to_pi(phi[k11] - phi[k10])
                    + wrap_to_pi(phi[k01] - phi[k11]) + wrap_to_pi(phi[k00] - phi[k01]))
            residues.append(float(loop))
    return residues


def build_stairstep_field_geometric(diameters_row_nm, complex_row, pixels_per_pitch=128,
                                     smooth_pixels=2.0):
    """Replaces build_stairstep_field + gaussian_rolloff_filter for a single complex row
    (t_row or r_row): blends magnitude and unwrapped phase separately, then recombines."""
    mag_row = jnp.abs(complex_row).astype(jnp.complex128)
    phi_row = unwrap_tile_phases(complex_row).astype(jnp.complex128)

    mag_field, X, Y, dx, dy = build_stairstep_field(diameters_row_nm, mag_row, pixels_per_pitch)
    phi_field, _, _, _, _ = build_stairstep_field(diameters_row_nm, phi_row, pixels_per_pitch)

    _, _, _, _, _, _, FX, FY = generate_coordinates(mag_field.shape[0], mag_field.shape[1], dx, dy)
    sigma_real = smooth_pixels * dx
    mag_blur = gaussian_rolloff_filter(mag_field, FX, FY, sigma_real).real
    phi_blur = gaussian_rolloff_filter(phi_field, FX, FY, sigma_real).real

    return mag_blur * jnp.exp(1j * phi_blur), X, Y, dx, dy


# ============================================================================
# Drop-in replacements for propagate_to_monitors / build_and_propagate_sample
# ============================================================================
def propagate_to_monitors_geometric(diameters_row_nm, trans_row, refl_row, smooth_pixels=2.0):
    trans_field, X, Y, dx, dy = build_stairstep_field_geometric(
        diameters_row_nm, trans_row, smooth_pixels=smooth_pixels)
    refl_field, _, _, _, _ = build_stairstep_field_geometric(
        diameters_row_nm, refl_row, smooth_pixels=smooth_pixels)

    _, _, _, _, _, _, FX, FY = generate_coordinates(trans_field.shape[0], trans_field.shape[1], dx, dy)
    up_field = angular_spectrum_propagate(trans_field, FX, FY, up_monitor, wavelength)
    down_field = angular_spectrum_propagate(refl_field, FX, FY, down_monitor, wavelength / n_sub)
    return up_field, down_field, trans_field, X, Y, dx, dy


@jax.jit
def build_and_propagate_sample_geometric(diameters_row_nm, t_row, r_row):
    return propagate_to_monitors_geometric(diameters_row_nm, t_row, r_row)


# ============================================================================
# Standalone proof: synthetic 9-tile sample with one deliberately near-antipodal,
# similar-magnitude adjacent pair (the sample_000-style failure mode)
# ============================================================================
if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mags = jnp.array([0.90, 0.85, 0.88, 0.80, 0.92, 0.83, 0.87, 0.91, 0.86])
    phases_deg = jnp.array([170., -15., 40., 90., -60., 130., -120., 10., -100.])
    t_row = (mags * jnp.exp(1j * jnp.deg2rad(phases_deg))).astype(jnp.complex128)
    dummy_diam = jnp.zeros(9)  # unused inside build_stairstep_field, kept for signature parity

    print("wrapped tile phases (deg):  ", np.round(np.array(phases_deg), 1))
    print("unwrapped tile phases (deg):", np.round(np.array(jnp.rad2deg(unwrap_tile_phases(t_row))), 1))
    print("loop residues (should be ~0):", [round(r, 4) for r in loop_residues(t_row)])

    naive_field, X, Y, dx, dy = build_stairstep_field(dummy_diam, t_row)
    _, _, _, _, _, _, FX, FY = generate_coordinates(naive_field.shape[0], naive_field.shape[1], dx, dy)
    naive_blur = gaussian_rolloff_filter(naive_field, FX, FY, 2.0 * dx)

    fixed_blur, X2, Y2, dx2, dy2 = build_stairstep_field_geometric(dummy_diam, t_row)

    r_naive = check_nyquist(naive_blur, dx, dy)
    r_fixed = check_nyquist(fixed_blur, dx2, dy2)
    print(f"\nNyquist ratio   naive complex blend: {r_naive * 100:5.1f}%")
    print(f"Nyquist ratio   mag+unwrap blend:    {r_fixed * 100:5.1f}%")
    print(f"\nmin |field|     naive: {float(jnp.min(jnp.abs(naive_blur))):.4f}   "
          f"(tile |t| ranges {float(mags.min()):.2f}-{float(mags.max()):.2f})")
    print(f"min |field|     fixed: {float(jnp.min(jnp.abs(fixed_blur))):.4f}")

    i_row, j_range = 64, slice(96, 161)
    naive_slice = np.array(naive_blur[i_row, j_range])
    fixed_slice = np.array(fixed_blur[i_row, j_range])
    y_coords = np.array(Y[i_row, j_range])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    theta = np.linspace(0, 2 * np.pi, 200)
    for rr in (0.5, 0.7, 0.9):
        ax.plot(rr * np.cos(theta), rr * np.sin(theta), color='0.9', lw=0.7, zorder=0)
    ax.plot(naive_slice.real, naive_slice.imag, '-o', ms=3, color='crimson', label='naive complex blend')
    ax.plot(fixed_slice.real, fixed_slice.imag, '-o', ms=3, color='teal', label='mag+unwrap blend')
    ax.scatter([float(t_row[0].real), float(t_row[1].real)],
               [float(t_row[0].imag), float(t_row[1].imag)], color='k', zorder=5, label='t0, t1')
    ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
    ax.set_title("path through the complex plane\ncrossing the t0/t1 boundary")
    ax.set_xlabel("Re(t)"); ax.set_ylabel("Im(t)")
    ax.legend(fontsize=8, loc='upper left'); ax.set_aspect('equal')

    ax = axes[1]
    ax.plot(y_coords, np.abs(naive_slice), '-o', ms=3, color='crimson', label='naive complex blend')
    ax.plot(y_coords, np.abs(fixed_slice), '-o', ms=3, color='teal', label='mag+unwrap blend')
    ax.axhline(float(mags[0]), color='0.7', ls='--', lw=1)
    ax.axhline(float(mags[1]), color='0.7', ls='--', lw=1)
    ax.set_xlabel("position across boundary (nm)"); ax.set_ylabel("|t|")
    ax.set_title("magnitude across the boundary"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(y_coords, np.unwrap(np.angle(naive_slice)) * 180 / np.pi, '-o', ms=3, color='crimson', label='naive complex blend')
    ax.plot(y_coords, np.unwrap(np.angle(fixed_slice)) * 180 / np.pi, '-o', ms=3, color='teal', label='mag+unwrap blend')
    ax.set_xlabel("position across boundary (nm)"); ax.set_ylabel("phase (deg)")
    ax.set_title("phase across the boundary"); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("demo_before_after.png", dpi=140)
    print("\nsaved demo_before_after.png")