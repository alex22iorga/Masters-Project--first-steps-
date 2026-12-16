import jax
import jax.numpy as jnp
import fmmax
import dataclasses
import numpy as np
import matplotlib.pyplot as plt
import datetime
import os

# Refractive indices for the stack (Glass -> TiO2 -> Air)
n_sub = 1.4759
n_tio2 = 2.46 + 0.00257j

# Parameters
n_array = 3
pitch = 225.0
wavelength = 493.55

# Fixed diameter sweep (nm)
min_width, max_width, step_size = 70.0, 170.0, 25.0


# Single Pillar
def build_isolated_pillar_solver(approx_terms):
    # 1. Parameters & Stack Definition
    theta = 0.0
    grid_size = 2 ** 9
    smooth_pixels = 2.0

    # Glass (borofloat) -> MS (TiO2) -> Air
    thicknesses = [0.0, 680.0, 0.0]
    is_structured = [0, 1, 0]
    indices = [n_sub, [n_tio2, 1.0], 1.0]

    idx_struct = is_structured.index(1)
    t_meta = thicknesses[idx_struct]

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
        formulation=fmmax.fmm.Formulation.FFT,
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

        return T, phase_t, R, phase_r

    # 5. Execution
    @jax.jit
    @jax.vmap
    def batched(d):
        return assemble_and_extract(solve_pillar(d), jnp.asarray(thicknesses))
    return batched, expansion.num_terms


# Run the Code
if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)

    # List of approximate terms to sweep over (for convergence testing)
    approx_terms_list = [32, 48, 64, 96, 128, 160, 192, 224, 256, 350, 450, 512, 600, 700]

    # 1. Fixed diameter sweep
    flat_diameters = jnp.arange(min_width, max_width + step_size / 2, step_size)
    n_flat = flat_diameters.shape[0]
    print(f"Sweeping {n_flat} diameters from {min_width}nm to {max_width}nm...")
    batch_size = 90

    def run_for_approx_terms(approx_terms):
        batched_solver, num_terms = build_isolated_pillar_solver(approx_terms)

        T_chunks, phase_t_chunks, R_chunks, phase_r_chunks = [], [], [], []
        for i in range(0, n_flat, batch_size):
            chunk = flat_diameters[i:i + batch_size]
            T_c, phase_t_c, R_c, phase_r_c = batched_solver(chunk)
            T_chunks.append(T_c); phase_t_chunks.append(phase_t_c)
            R_chunks.append(R_c); phase_r_chunks.append(phase_r_c)

        T_all = np.array(jnp.concatenate(T_chunks))
        phase_t_all = np.array(jnp.concatenate(phase_t_chunks))
        R_all = np.array(jnp.concatenate(R_chunks))
        phase_r_all = np.array(jnp.concatenate(phase_r_chunks))

        return T_all, phase_t_all, R_all, phase_r_all, num_terms

    # 2. Sweep over different numbers of approximate terms for convergence testing
    convergence_results = {}
    for approx_terms in approx_terms_list:
        print(f"\nRunning convergence test with approx_terms = {approx_terms}...")
        T_out, phase_t_out, R_out, phase_r_out, num_terms = run_for_approx_terms(approx_terms)
        print(f"Reflectance R: min={R_out.min():.2e}, mean={R_out.mean():.2e}, max={R_out.max():.2e}")
        print(f"Transmittance T: min={T_out.min():.2e}, mean={T_out.mean():.2e}, max={T_out.max():.2e}")
        print(f"T + R: min={(T_out + R_out).min():.4f}, max={(T_out + R_out).max():.4f} (should be <=1, close to 1)")
        convergence_results[approx_terms] = {
            "num_terms": num_terms,
            "transmittance": T_out,
            "phase_t": phase_t_out,
            "reflectance": R_out,
            "phase_r": phase_r_out,
        }
        

    # 3. Convergence Plots
    plot_indices = np.arange(n_flat)
    terms_sorted = sorted(convergence_results.keys())
    num_terms_sorted = [convergence_results[a]["num_terms"] for a in terms_sorted]

    # 2.1. Save raw convergence data (so plots can be regenerated without rerunning the sweep)
    np.savez(
        "convergence_results.npz",
        approx_terms_list=np.array(terms_sorted),
        num_terms_list=np.array(num_terms_sorted),
        diameters=np.array(flat_diameters),
        transmittance=np.array([convergence_results[a]["transmittance"] for a in terms_sorted]),
        phase_t=np.array([convergence_results[a]["phase_t"] for a in terms_sorted]),
        reflectance=np.array([convergence_results[a]["reflectance"] for a in terms_sorted]),
        phase_r=np.array([convergence_results[a]["phase_r"] for a in terms_sorted]),
    )
    print("Saved raw convergence data to convergence_results.npz")


    # 3.1. Convergence Plot: transmitted phase vs. approx_terms, one line per sampled pillar
    fig, ax = plt.subplots(figsize=(6, 4))
    for pi in plot_indices:
        # Unwrap along the approx_terms axis (the only axis where phase varies
        # continuously) -- NOT across unrelated pillars.
        phase_vs_terms = np.unwrap([convergence_results[a]["phase_t"][pi] for a in terms_sorted])
        ax.plot(num_terms_sorted, phase_vs_terms, marker="o", label=f"d={float(flat_diameters[pi]):.0f}nm")
    ax.set_xlabel("Number of Fourier terms")
    ax.set_ylabel("Transmitted phase (rad)")
    ax.set_title("LPA phase convergence vs. approx_terms")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig("convergence_phase_transmitted.png", dpi=150)

    # 3.2. Convergence Plot: reflected phase vs. approx_terms, one line per sampled pillar
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for pi in plot_indices:
        phase_vs_terms = np.unwrap([convergence_results[a]["phase_r"][pi] for a in terms_sorted])
        ax2.plot(num_terms_sorted, phase_vs_terms, marker="o", label=f"d={float(flat_diameters[pi]):.0f}nm")
    ax2.set_xlabel("Number of Fourier terms")
    ax2.set_ylabel("Reflected phase (rad)")
    ax2.set_title("LPA phase convergence vs. approx_terms")
    ax2.legend(fontsize=7, ncol=2)
    fig2.tight_layout()
    fig2.savefig("convergence_phase_reflected.png", dpi=150)

    # 3.3. Convergence Plot: transmittance vs. approx_terms, one line per sampled pillar
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    for pi in plot_indices:
        T_vs_terms = [convergence_results[a]["transmittance"][pi] for a in terms_sorted]
        ax3.plot(num_terms_sorted, T_vs_terms, marker="o", label=f"d={float(flat_diameters[pi]):.0f}nm")
    ax3.set_xlabel("Number of Fourier terms")
    ax3.set_ylabel("Transmittance T")
    ax3.set_title("LPA transmittance convergence vs. approx_terms")
    ax3.legend(fontsize=7, ncol=2)
    fig3.tight_layout()
    fig3.savefig("convergence_transmittance.png", dpi=150)

    # 3.4. Convergence Plot: reflectance vs. approx_terms, one line per sampled pillar
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    for pi in plot_indices:
        R_vs_terms = [convergence_results[a]["reflectance"][pi] for a in terms_sorted]
        ax4.plot(num_terms_sorted, R_vs_terms, marker="o", label=f"d={float(flat_diameters[pi]):.0f}nm")
    ax4.set_xlabel("Number of Fourier terms")
    ax4.set_ylabel("Reflectance R")
    ax4.set_title("LPA reflectance convergence vs. approx_terms")
    ax4.legend(fontsize=7, ncol=2)
    fig4.tight_layout()
    fig4.savefig("convergence_reflectance.png", dpi=150)

    print("Saved convergence plots: convergence_phase_transmitted.png, "
          "convergence_phase_reflected.png, convergence_transmittance.png, convergence_reflectance.png")