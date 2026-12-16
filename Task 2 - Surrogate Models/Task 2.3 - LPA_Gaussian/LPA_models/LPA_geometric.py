import jax
import jax.numpy as jnp
import fmmax
import dataclasses
import numpy as np
import matplotlib.pyplot as plt
import datetime
import os
import time
import zipfile
import pandas as pd

# Refractive indices for the stack (Glass -> TiO2 -> Air)
n_sub = 1.4759
n_tio2 = 2.46 + 0.00257j

# Parameters
n_array = 3
pitch = 225.0
wavelength = 493.55

# Monitors
up_monitor = 250.0     # air gap: top-of-pillars -> up monitor
down_monitor = -400.0        # substrate gap: bottom-of-pillars -> down monitor (negative z)

# Core Library
def generate_coordinates(Nx: int, Ny: int, dx: float, dy: float):
    """Generates both real-space and frequency-space coordinate grids."""
    x = jnp.arange(-Nx // 2, Nx // 2) * dx
    y = jnp.arange(-Ny // 2, Ny // 2) * dy
    X, Y = jnp.meshgrid(x, y, indexing='xy')

    fx = jnp.fft.fftfreq(Nx, d=dx)
    fy = jnp.fft.fftfreq(Ny, d=dy)
    FX, FY = jnp.meshgrid(fx, fy, indexing='xy')

    return x, y, X, Y, fx, fy, FX, FY


def angular_spectrum_propagate(
        field: jnp.ndarray,
        FX: jnp.ndarray,
        FY: jnp.ndarray,
        z: float,
        wavelength: float
) -> jnp.ndarray:
    """Propagates a 2D scalar optical field using the Angular Spectrum Method."""
    arg = 1.0 - (wavelength * FX) ** 2 - (wavelength * FY) ** 2
    propagating_mask = arg >= 0

    """We use  |z| to include the backward propagation"""
    phase = 2.0 * jnp.pi * (jnp.abs(z)  / wavelength) * jnp.sqrt(jnp.maximum(arg, 0.0))
    H = jnp.where(propagating_mask, jnp.exp(1j * phase), 0.0j)

    F_field = jnp.fft.fft2(field, norm="ortho")
    F_field_prop = F_field * H
    field_out = jnp.fft.ifft2(F_field_prop, norm="ortho")

    return field_out


def check_nyquist(field: jnp.ndarray, dx: float, dy: float, threshold: float = 1e-6):
    """Numerically checks if an arbitrary complex field is sampled sufficiently."""
    I = jnp.abs(field) ** 2
    max_I = jnp.max(I)
    mask = I > (threshold * max_I)

    safe_abs = jnp.where(mask, jnp.abs(field), 1.0)
    V = jnp.where(mask, field / safe_abs, 0.0j)

    dV_dx_complex = V[:, 1:] * jnp.conj(V[:, :-1])
    dV_dy_complex = V[1:, :] * jnp.conj(V[:-1, :])

    dphi_dx = jnp.angle(dV_dx_complex)
    dphi_dy = jnp.angle(dV_dy_complex)

    mask_x = mask[:, 1:] & mask[:, :-1]
    mask_y = mask[1:, :] & mask[:-1, :]

    fx_local = jnp.where(mask_x, jnp.abs(dphi_dx) / (2.0 * jnp.pi * dx), 0.0)
    fy_local = jnp.where(mask_y, jnp.abs(dphi_dy) / (2.0 * jnp.pi * dy), 0.0)

    f_max_x = float(jnp.max(fx_local))
    f_max_y = float(jnp.max(fy_local))

    f_nyq_x = 1.0 / (2.0 * dx)
    f_nyq_y = 1.0 / (2.0 * dy)

    ratio_x = f_max_x / f_nyq_x
    ratio_y = f_max_y / f_nyq_y
    max_ratio = max(ratio_x, ratio_y)

    print("--- Generalized Numerical Nyquist Check ---")
    print(f"Max Freq X: {f_max_x / 1000:.2f} lp/mm | Nyquist X: {f_nyq_x / 1000:.2f} lp/mm")
    print(f"Max Freq Y: {f_max_y / 1000:.2f} lp/mm | Nyquist Y: {f_nyq_y / 1000:.2f} lp/mm")

    if max_ratio < 0.5:
        print("Status: SUFFICIENTLY SAMPLED.")
        print(f"The highest frequency is only {max_ratio * 100:.1f}% of the Nyquist limit.")
    elif max_ratio < 0.95:
        print("Status: APPROACHING NYQUIST LIMIT.")
        print(f"The highest frequency is {max_ratio * 100:.1f}% of the Nyquist limit. Proceed with caution.")
    else:
        print("Status: INDETERMINATE / ALIASED.")
        print("The measured frequency is riding the mathematical Nyquist boundary (>95%).")
    print("-------------------------------------------\n")


# Single Pillar
def build_isolated_pillar_solver():
    # 1. Parameters & Stack Definition
    theta = 0.0
    grid_size = 2 ** 9
    approx_terms = 150
    smooth_pixels = 2.0

    # Glass (borofloat) -> MS (TiO2) -> Air
    thicknesses = [0.0, 680.0, 0.0]
    is_structured = [0, 1, 0]
    indices = [n_sub, [n_tio2, 1.0], 1.0]
    idx_struct = is_structured.index(1)

    # 2. Global Pre-Computations (Run Once)
    primitive_lattice_vectors = fmmax.basis.LatticeVectors(
        u=jnp.array([pitch, 0.0]), v=jnp.array([0.0, pitch])
    )
    expansion = fmmax.basis.generate_expansion(
        primitive_lattice_vectors, approximate_num_terms=approx_terms
    )

    # Rigorous wavevector setup (using Layer 0 permittivity)
    in_plane_wavevector = fmmax.basis.plane_wave_in_plane_wavevector(
        wavelength=jnp.asarray(wavelength),
        polar_angle=jnp.asarray(theta),
        azimuthal_angle=0.0,
        permittivity=jnp.asarray(indices[0]) ** 2
    )

    solve_kw = dict(
        wavelength=jnp.asarray(wavelength),
        in_plane_wavevector=in_plane_wavevector,
        primitive_lattice_vectors=primitive_lattice_vectors,
        expansion=expansion,
        formulation=fmmax.fmm.Formulation.JONES_DIRECT,
    )

    # Pre-solve all uniform layers (cached permanently)
    uniform_solves = {}
    for i, (is_struct, idx_data) in enumerate(zip(is_structured, indices)):
        if not is_struct:
            eps = jnp.full((1, 1), jnp.asarray(idx_data) ** 2, dtype=jnp.complex128)
            uniform_solves[i] = fmmax.fmm.eigensolve_isotropic_media(permittivity=eps, **solve_kw)


    # 3. Isolated Pillar Eigensolve (JIT Compiled)
    @jax.jit
    def solve_pillar(w):
        """Generates the smoothed geometry and computes ONLY the pillar eigensolution."""
        x_fft = jnp.fft.fftfreq(grid_size) * pitch
        y_fft = jnp.fft.fftfreq(grid_size) * pitch
        X, Y = jnp.meshgrid(x_fft, y_fft, indexing="ij")

        smooth_width = smooth_pixels * (pitch / grid_size)
        sdf = jnp.sqrt(X ** 2 + Y ** 2) - (w / 2)
        mask = 0.5 * (1.0 - jnp.tanh(sdf / smooth_width))

        n_pil, n_int = indices[idx_struct]
        eps = (mask * n_pil ** 2 + (1.0 - mask) * n_int ** 2).astype(jnp.complex128)

        return fmmax.fmm.eigensolve_isotropic_media(permittivity=eps, **solve_kw)


    # 4. Rigorous S-Matrix Assembly & Extraction (JIT Compiled)
    @jax.jit
    def assemble_and_extract(pillar_solve, thick_array):
        """Cascades pre-computed eigensolves through given thicknesses and extracts rigourous physics."""
        # 4a. Build full list of solves
        layer_solves = [None] * len(thicknesses)
        for i, sol in uniform_solves.items():
            layer_solves[i] = sol
        layer_solves[idx_struct] = pillar_solve

        # 4b. S-Matrix Cascade
        # Uses python lists, which avoids the scan constraints and is extremely fast for small stacks
        s_matrix = fmmax.scattering.stack_s_matrix(layer_solves, thick_array)

        # 4c. Rigorous Extraction (TE Polarization)
        num_terms = expansion.num_terms
        
        # Index `num_terms` (not 0) excites the zero-order Ex eigenmode, not Ey --
        # # verified empirically against fmmax.fields.fields_from_wave_amplitudes...
        a0 = jnp.zeros(2 * num_terms, dtype=jnp.complex128).at[num_terms].set(1.0 + 0.0j)
        bN = jnp.zeros_like(a0)

        aN = s_matrix.s11 @ a0 + s_matrix.s12 @ bN
        b0 = s_matrix.s21 @ a0 + s_matrix.s22 @ bN

        layer0, layerN = layer_solves[0], layer_solves[-1]
        a0_col, b0_col, aN_col = a0[:, jnp.newaxis], b0[:, jnp.newaxis], aN[:, jnp.newaxis]
        zeros_col = jnp.zeros_like(a0_col)

        (ex_inc, _, _), _ = fmmax.fields.fields_from_wave_amplitudes(a0_col, zeros_col, layer0)
        (ex_refl, _, _), _ = fmmax.fields.fields_from_wave_amplitudes(zeros_col, b0_col, layer0)
        (ex_trn, _, _), _ = fmmax.fields.fields_from_wave_amplitudes(aN_col, zeros_col, layerN)

        t = ex_trn[0, 0] / ex_inc[0, 0]
        r = ex_refl[0, 0] / ex_inc[0, 0]
        phase_t = jnp.angle(t)
        phase_r = jnp.angle(r)

        flux_layer0 = fmmax.fields.eigenmode_poynting_flux(layer0)
        flux_layerN = fmmax.fields.eigenmode_poynting_flux(layerN)

        inc_power = jnp.sum(flux_layer0 * jnp.abs(a0) ** 2)
        trn_power = jnp.sum(flux_layerN * jnp.abs(aN) ** 2)
        refl_power = jnp.sum(flux_layer0 * jnp.abs(b0) ** 2)

        T = trn_power / inc_power
        R = refl_power / inc_power

        return t, r, T, R

    # 5. Execution
    @jax.jit
    @jax.vmap
    def batched(d):
        return assemble_and_extract(solve_pillar(d), jnp.asarray(thicknesses))
    return batched


# Load Diameters
def load_random_diameters_nm(zip_filename="batch_sweep_3x3matrix.zip"):
    """Loads the same random 3x3 pillar diameter samples used by idea.py / Tidy3D.py."""
    with zipfile.ZipFile(zip_filename, 'r') as zipf:
        with zipf.open("diameters.csv") as f:
            diameters_df = pd.read_csv(f)

    sample_names = diameters_df["sample"].to_numpy()
    pillar_cols = [f"pillar_{i}" for i in range(9)]
    diameters_nm = jnp.asarray(diameters_df[pillar_cols].to_numpy() * 1000.0)
    return sample_names, diameters_nm


# Build Geometric-Blend Field
def build_geometric_field(complex_field_row, pixels_per_pitch=128, smooth_pixels=2.0):
    """Builds the 3x3 mosaic by blending magnitude linearly and phase along
    the shortest angular path near each tile boundary (bilinearly across
    all 4 neighbors at corners, periodic-wrapped at the domain edge),
    instead of blending the raw complex values. A straight complex blend
    between two near-antipodal, similar-magnitude tiles passes close to
    zero amplitude, where phase becomes hypersensitive to position;
    blending magnitude and phase separately never creates that dip."""
    grid_size = n_array * pixels_per_pitch
    lattice_pitch = n_array * pitch
    dx = dy = lattice_pitch / grid_size

    coords = (jnp.arange(grid_size) + 0.5) * dx - lattice_pitch / 2
    X, Y = jnp.meshgrid(coords, coords, indexing="ij")

    mag_row = jnp.abs(complex_field_row)
    phase_row = jnp.angle(complex_field_row)

    def axis_weights(coord):
        u = (coord + lattice_pitch / 2) / pitch - 0.5  # integer exactly at each tile center
        idx0 = jnp.floor(u).astype(int)
        idx1 = idx0 + 1
        boundary_dist = (u - idx0 - 0.5) * pitch  # signed distance (nm) from the idx0/idx1 boundary
        weight = 0.5 * (1.0 + jnp.tanh(boundary_dist / (smooth_pixels * dx)))
        return idx0 % n_array, idx1 % n_array, weight

    ix0, ix1, sx = axis_weights(X)
    iy0, iy1, sy = axis_weights(Y)

    def gather(ix, iy):
        k = ix * n_array + iy
        return mag_row[k], phase_row[k]

    m00, p00 = gather(ix0, iy0)
    m10, p10 = gather(ix1, iy0)
    m01, p01 = gather(ix0, iy1)
    m11, p11 = gather(ix1, iy1)

    mag = ((1 - sx) * (1 - sy) * m00 + sx * (1 - sy) * m10 +
           (1 - sx) * sy * m01 + sx * sy * m11)

    # Unwrap the other 3 corners' phase relative to (ix0,iy0) so the blend
    # always takes the shortest angular path, then bilinear-blend those
    # (now ordinary, non-wrapping) deltas and add the reference back.
    d10 = jnp.angle(jnp.exp(1j * (p10 - p00)))
    d01 = jnp.angle(jnp.exp(1j * (p01 - p00)))
    d11 = jnp.angle(jnp.exp(1j * (p11 - p00)))
    phase = p00 + sx * (1 - sy) * d10 + (1 - sx) * sy * d01 + sx * sy * d11

    field = mag * jnp.exp(1j * phase)
    return field, X, Y, dx, dy




# Propagate
def propagate_to_monitors(trans_field, refl_field, dx, dy):
    """Angular-spectrum propagates the transmission near-field (referenced
    at the top of the pillars, in air) up to Tidy3D's field_up plane, and
    the reflection near-field (referenced at the bottom of the pillars, in
    substrate) down to Tidy3D's field_down plane."""
    grid_size = trans_field.shape[0]
    _, _, _, _, _, _, FX, FY = generate_coordinates(grid_size, grid_size, dx, dy)

    up_field = angular_spectrum_propagate(trans_field, FX, FY, up_monitor, wavelength)
    down_field = angular_spectrum_propagate(refl_field, FX, FY, down_monitor, wavelength / n_sub)
    return up_field, down_field


@jax.jit
def build_and_propagate_sample(diameters_row_nm, t_row, r_row):
    """Fuses both geometric field builds and the propagation to both monitors
    into a single compiled call, so one sample = one dispatched kernel instead
    of ~15-20 separately-dispatched eager ops."""
    trans_field, X, Y, dx, dy = build_geometric_field(t_row)
    refl_field, _, _, _, _ = build_geometric_field(r_row)
    up_field, down_field = propagate_to_monitors(trans_field, refl_field, dx, dy)
    return up_field, down_field, trans_field, X, Y, dx, dy


# Run the Code
if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)

    t_start = time.time()

    # 1. Load the random 3x3 pillar diameter samples (same LHS draws as Tidy3D.py)
    sample_names, diameters_nm = load_random_diameters_nm()
    n_samples = diameters_nm.shape[0]
    print(f"Loaded {n_samples} random 3x3 pillar samples", flush=True)

    # 2. Build the isolated-pillar (LPA) library and solve every diameter
    # that actually appears (all 9 pillars x all samples), chunked for memory safety.
    batched_solver = build_isolated_pillar_solver()

    flat_diameters = diameters_nm.reshape(-1)
    n_flat = flat_diameters.shape[0]
    batch_size = 10
    t_chunks, r_chunks, T_chunks, R_chunks = [], [], [], []
    for i in range(0, n_flat, batch_size):
        chunk = flat_diameters[i:i + batch_size]
        t_c, r_c, T_c, R_c = batched_solver(chunk)
        t_chunks.append(t_c); r_chunks.append(r_c)
        T_chunks.append(T_c); R_chunks.append(R_c)

    t_all = jnp.concatenate(t_chunks).reshape(n_samples, 9)
    r_all = jnp.concatenate(r_chunks).reshape(n_samples, 9)
    T_all = jnp.concatenate(T_chunks).reshape(n_samples, 9)  # diagnostic only
    R_all = jnp.concatenate(R_chunks).reshape(n_samples, 9)  # diagnostic only
    t_eigensolve = time.time()
    print(f"Isolated-pillar LPA library solved for all samples. "
          f"[{t_eigensolve - t_start:.1f}s]", flush=True)

    # 3. Build the stair-step near-field mosaic per sample and propagate to both
    # monitors. Fields are written straight into disk-backed memmaps instead of
    # collected in Python lists: at 8192 samples x 2 monitors x 384x384 complex128,
    # holding everything in RAM before the final np.stack needs ~38-40 GB, which
    # exceeds this machine's 16 GB of physical memory and OOM-kills the kernel
    # (silently -- no Python exception, just a dead process) before it can finish.
    grid_size = n_array * 128  # matches build_geometric_field's default pixels_per_pitch
    tmp_up_path = "lpa_up_fields.tmp.npy"
    tmp_down_path = "lpa_down_fields.tmp.npy"
    lpa_up_fields = np.lib.format.open_memmap(
        tmp_up_path, mode="w+", dtype=np.complex128, shape=(n_samples, grid_size, grid_size)
    )
    lpa_down_fields = np.lib.format.open_memmap(
        tmp_down_path, mode="w+", dtype=np.complex128, shape=(n_samples, grid_size, grid_size)
    )
    X_nm = Y_nm = None

    for i in range(n_samples):
        up_field, down_field, trans_field, X_nm, Y_nm, dx, dy = build_and_propagate_sample(
            diameters_nm[i], t_all[i], r_all[i]
        )
        lpa_up_fields[i] = np.asarray(up_field)
        lpa_down_fields[i] = np.asarray(down_field)

        if i == 0:
            check_nyquist(trans_field, dx, dy)
        if (i + 1) % 25 == 0:
            lpa_up_fields.flush()
            lpa_down_fields.flush()
            print(f"  Propagated {i + 1}/{n_samples} samples...", flush=True)

    lpa_up_fields.flush()
    lpa_down_fields.flush()
    t_propagate = time.time()
    print(f"Propagated {n_samples} samples to both monitors "
          f"(up: +{up_monitor:.0f}nm in air, down: {down_monitor:.0f}nm in substrate). "
          f"[{t_propagate - t_eigensolve:.1f}s]", flush=True)

    # 4. Save results for downstream use (e.g. as compare.py's LPA/RCWA reference field).
    # np.savez still takes both field arrays as arguments, but by this point they're
    # memmaps (not process-heap arrays), so it streams each one to the zip archive
    # without re-inflating peak RAM the way the old np.stack()-of-lists did.
    out_filename = "LPA_3x3_predicted_fields.npz"
    np.savez(
        out_filename,
        sample_names=sample_names,
        diameters_nm=np.array(diameters_nm),
        field_up=lpa_up_fields,
        field_down=lpa_down_fields,
        x_nm=np.array(X_nm[:, 0]),
        y_nm=np.array(Y_nm[0, :]),
        wavelength=wavelength,
        dz_up_nm=up_monitor,
        dz_down_nm=down_monitor,
    )
    print(f"Saved LPA-predicted monitor fields to {out_filename}")

    del lpa_up_fields, lpa_down_fields
    os.remove(tmp_up_path)
    os.remove(tmp_down_path)