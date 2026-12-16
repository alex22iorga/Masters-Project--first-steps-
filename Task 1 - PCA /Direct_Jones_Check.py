import jax
import jax.numpy as jnp
import fmmax

jax.config.update("jax_enable_x64", True)

pitch = 225.0
wavelength = 493.55
n_sub = 1.4759

primitive_lattice_vectors = fmmax.basis.LatticeVectors(
    u=jnp.array([pitch, 0.0]), v=jnp.array([0.0, pitch])
)
expansion = fmmax.basis.generate_expansion(
    primitive_lattice_vectors, approximate_num_terms=64
)

# Sanity check #1: confirm which row of the expansion is the (0,0) zero order.
# Don't assume it's row 0 -- print it and check.
print("Basis coefficients (first 5 rows):")
print(expansion.basis_coefficients[:5])
zero_order_idx = jnp.argmin(jnp.sum(jnp.abs(expansion.basis_coefficients), axis=1))
print(f"Zero order (0,0) is at row index: {zero_order_idx}")

in_plane_wavevector = fmmax.basis.plane_wave_in_plane_wavevector(
    wavelength=jnp.asarray(wavelength),
    polar_angle=jnp.asarray(0.0),
    azimuthal_angle=0.0,
    permittivity=jnp.asarray(n_sub) ** 2,
)

solve_kw = dict(
    wavelength=jnp.asarray(wavelength),
    in_plane_wavevector=in_plane_wavevector,
    primitive_lattice_vectors=primitive_lattice_vectors,
    expansion=expansion,
    formulation=fmmax.fmm.Formulation.JONES_DIRECT,
)

eps = jnp.full((1, 1), jnp.asarray(n_sub) ** 2, dtype=jnp.complex128)
layer_solve = fmmax.fmm.eigensolve_isotropic_media(permittivity=eps, **solve_kw)

num_terms = expansion.num_terms
zi = int(zero_order_idx)

# Test A: excite index `zi` (i.e. index 0 in your current convention if zero order == row 0)
a0_A = jnp.zeros(2 * num_terms, dtype=jnp.complex128).at[zi].set(1.0 + 0.0j)
zeros_col = jnp.zeros((2 * num_terms, 1), dtype=jnp.complex128)
(ex_A, ey_A, _), _ = fmmax.fields.fields_from_wave_amplitudes(
    a0_A[:, jnp.newaxis], zeros_col, layer_solve
)
print(f"\nExciting index {zi} (first block):")
print(f"  Ex[0,0] = {ex_A[0,0]}")
print(f"  Ey[0,0] = {ey_A[0,0]}")

# Test B: excite index `zi + num_terms` (second block -- what your code currently uses)
a0_B = jnp.zeros(2 * num_terms, dtype=jnp.complex128).at[zi + num_terms].set(1.0 + 0.0j)
(ex_B, ey_B, _), _ = fmmax.fields.fields_from_wave_amplitudes(
    a0_B[:, jnp.newaxis], zeros_col, layer_solve
)
print(f"\nExciting index {zi + num_terms} (second block, what your code uses):")
print(f"  Ex[0,0] = {ex_B[0,0]}")
print(f"  Ey[0,0] = {ey_B[0,0]}")