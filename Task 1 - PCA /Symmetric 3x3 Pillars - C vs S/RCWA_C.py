import jax
import jax.numpy as jnp
import fmmax
import dataclasses
import functools
import numpy as np
import matplotlib.pyplot as plt
import datetime
import os


# Refractive indices for the stack (Glass -> TiO2 -> Air)
n_sub = 1.4759
n_tio2 = 2.46 + 0.00257j


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)

    # 1. Parameters & Stack Definition
    pitch = 225.0
    n_array = 3  # 3x3 supercell of identical pillars
    lattice_pitch = n_array * pitch  # RCWA lattice period is the full supercell, not a single pillar
    wavelength = 493.55
    theta = 0.0
    grid_size = n_array * 2 ** 9  # keep per-pillar sampling density constant as the domain grows
    approx_terms = n_array**2 * 250  # keep per-pillar Fourier resolution constant as the domain grows
    smooth_pixels = 2.0

    # Pillar center offsets within the supercell
    pillar_offsets = (jnp.arange(n_array) - (n_array - 1) / 2) * pitch

    # Glass (borofloat) -> MS (TiO2) -> Air
    thicknesses = [0.0, 680.0, 0.0]
    is_structured = [0, 1, 0]
    indices = [n_sub, [n_tio2, 1.0], 1.0]

    idx_struct = is_structured.index(1)
    t_meta = thicknesses[idx_struct]

    min_width, max_width, step_size = 70.0, 170.0, 20.0
    widths = jnp.arange(min_width, max_width + step_size / 2, step_size)
    print(f"Sweeping {len(widths)} widths from {min_width}nm to {max_width}nm...")

    # 2. Global Pre-Computations (Run Once)
    primitive_lattice_vectors = fmmax.basis.LatticeVectors(
        u=jnp.array([lattice_pitch, 0.0]), v=jnp.array([0.0, lattice_pitch])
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
        """Generates the smoothed 3x3-pillar geometry and computes ONLY the pillar eigensolution."""
        x_fft = jnp.fft.fftfreq(grid_size) * lattice_pitch
        y_fft = jnp.fft.fftfreq(grid_size) * lattice_pitch
        X, Y = jnp.meshgrid(x_fft, y_fft, indexing="ij")

        smooth_width = smooth_pixels * (lattice_pitch / grid_size)

        # Union SDF over all 9 pillar centers (wrapped so pillars near the cell edge
        # still see their periodic images, matching Tidy3D's periodic supercell)
        cx, cy = jnp.meshgrid(pillar_offsets, pillar_offsets, indexing="ij")
        dx = (X[..., None] - cx.ravel())
        dx = dx - lattice_pitch * jnp.round(dx / lattice_pitch)
        dy = (Y[..., None] - cy.ravel())
        dy = dy - lattice_pitch * jnp.round(dy / lattice_pitch)
        sdf = jnp.min(jnp.sqrt(dx ** 2 + dy ** 2) - (w / 2), axis=-1)

        mask = 0.5 * (1.0 - jnp.tanh(sdf / smooth_width))

        n_pil, n_int = indices[idx_struct]
        eps = (mask * n_pil ** 2 + (1.0 - mask) * n_int ** 2).astype(jnp.complex128)

        return fmmax.fmm.eigensolve_isotropic_media(permittivity=eps, **solve_kw)


    # 4. Rigorous S-Matrix Assembly & Extraction (JIT Compiled)
    @jax.jit
    def assemble_and_extract(pillar_solve, thick_array, uniform_layer_solves):
        """Cascades pre-computed eigensolves through given thicknesses and extracts rigourous physics."""
        # 4a. Build full list of solves
        # uniform_layer_solves is passed in explicitly (rather than closed over) so that
        # JAX treats these large matrices as traced runtime inputs instead of embedding
        # them as compile-time constants, which otherwise makes XLA try to constant-fold
        # the S-matrix dot products between them (extremely slow to compile).
        layer_solves = [None] * len(thicknesses)
        for i, sol in uniform_layer_solves.items():
            layer_solves[i] = sol
        layer_solves[idx_struct] = pillar_solve

        # 4b. S-Matrix Cascade
        # Uses python lists, which avoids the scan constraints and is extremely fast for small stacks
        s_matrix = fmmax.scattering.stack_s_matrix(layer_solves, thick_array)

        # 4c. Rigorous Extraction (TE Polarization)
        num_terms = expansion.num_terms
        a0 = jnp.zeros(2 * num_terms, dtype=jnp.complex128).at[0].set(1.0 + 0.0j)
        bN = jnp.zeros_like(a0)

        aN = s_matrix.s11 @ a0 + s_matrix.s12 @ bN
        b0 = s_matrix.s21 @ a0 + s_matrix.s22 @ bN

        layer0, layerN = layer_solves[0], layer_solves[-1]
        a0_col, b0_col, aN_col = a0[:, jnp.newaxis], b0[:, jnp.newaxis], aN[:, jnp.newaxis]
        zeros_col = jnp.zeros_like(a0_col)

        e_field_inc, h_field_inc = fmmax.fields.fields_from_wave_amplitudes(a0_col, zeros_col, layer0)
        e_field_trn, h_field_trn = fmmax.fields.fields_from_wave_amplitudes(aN_col, zeros_col, layerN)

        # Real-space field above the central pillar (x=0, y=0), not the cell-averaged
        # zero diffraction order: sums all Fourier orders at that coordinate.
        x0, y0 = jnp.zeros(1), jnp.zeros(1)
        (_, ey_inc_r, _), _, _ = fmmax.fields.fields_on_coordinates(
            e_field_inc, h_field_inc, layer0, x=x0, y=y0
        )
        (_, ey_trn_r, _), _, _ = fmmax.fields.fields_on_coordinates(
            e_field_trn, h_field_trn, layerN, x=x0, y=y0
        )

        # Using TE (ey) component
        t = ey_trn_r[0, 0] / ey_inc_r[0, 0]
        phase = jnp.angle(t)

        flux_layer0 = fmmax.fields.eigenmode_poynting_flux(layer0)
        flux_layerN = fmmax.fields.eigenmode_poynting_flux(layerN)

        inc_power = jnp.sum(flux_layer0 * jnp.abs(a0) ** 2)
        trn_power = jnp.sum(flux_layerN * jnp.abs(aN) ** 2)
        T = trn_power / inc_power

        return T, phase


    # 5. Execution
    # uniform_layer_solves is passed through vmap with in_axes=None (broadcast, not
    # mapped) so it remains a traced jit input instead of a closed-over constant.
    @jax.jit
    @functools.partial(jax.vmap, in_axes=(0, None))
    def batched_sweep(w, uniform_layer_solves):
        """For a nominal sweep, we just chain the solver and assembly."""
        p_solve = solve_pillar(w)
        return assemble_and_extract(p_solve, jnp.asarray(thicknesses), uniform_layer_solves)


    # Memory-Safe Chunked Execution
    batch_size = 10
    T_results, phase_results = [], []

    for i in range(0, len(widths), batch_size):
        batch_widths = widths[i: i + batch_size]
        print(f"Solving batch {i // batch_size + 1}...")

        T_batch, phase_batch = batched_sweep(batch_widths, uniform_solves)
        T_results.append(T_batch)
        phase_results.append(phase_batch)

    T_all = jnp.concatenate(T_results)
    phase_all = np.unwrap(jnp.concatenate(phase_results))


    # 6. Generate Archive & Export Data
    # 6.1. Prepare core arrays (Anchoring phase to 0.0)
    widths_out = np.array(widths)
    T_out = np.array(T_all)
    phase_out = np.array(phase_all)

    # Extract exact lattice vectors for the GDS writer
    u_vec = np.array(primitive_lattice_vectors.u)
    v_vec = np.array(primitive_lattice_vectors.v)

    # 6.2. Extract Metadata
    metadata = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "shape": "circle",  # Critical for GDS polygon generation
        "lattice_type": "square",  # Context for the layout engine
        "pitch": pitch,
        "n_array": n_array,
        "lattice_pitch": lattice_pitch,
        "wavelength": wavelength,
        "theta": theta,
        "grid_size": grid_size,
        "approx_terms": approx_terms,
        "smooth_pixels": smooth_pixels,
        "thicknesses": thicknesses,
        "is_structured": is_structured,
        "n_substrate": float(np.real(indices[0])),
        "n_pillar": float(np.real(indices[idx_struct][0])),
        "n_cladding": float(np.real(indices[2]))
    }

    # 6.3. Read the executing script's own source code
    try:
        with open(__file__, 'r') as file:
            script_source = file.read()
    except Exception as e:
        script_source = f"Could not read script source: {e}"

    # 6.4. Save the Master Archive
    filename = f"2026-04-14_Tidy3D_compare_library_pitch_{int(pitch)}nm_h_{int(t_meta)}nm.npz"
    np.savez(
        filename,
        widths=widths_out,
        transmittance=T_out,
        phase=phase_out,
        lattice_u=u_vec,  # Basis vector 1 (e.g., [pitch, 0])
        lattice_v=v_vec,  # Basis vector 2 (e.g., [0, pitch])
        script_source=script_source,
        **metadata
    )

    print(f"\nSaved raw library data, metadata, and script source to {filename}")