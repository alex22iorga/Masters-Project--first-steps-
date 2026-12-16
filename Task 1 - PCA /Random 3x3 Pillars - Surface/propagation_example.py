import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

#branches from v3 to add the ANALYTIC factory creation / loading methods for later

def tukey_circular_aperture(X: jnp.ndarray, Y: jnp.ndarray, radius: float, alpha: float) -> jnp.ndarray:
    """Creates a Tukey circular aperture (tapered cosine window)."""
    r = jnp.sqrt(X ** 2 + Y ** 2) / radius
    if alpha == 0.0:
        return jnp.where(r <= 1.0, 1.0, 0.0)

    flat_mask = r < (1.0 - alpha)
    taper_mask = (r >= (1.0 - alpha)) & (r < 1.0)
    taper_arg = jnp.pi * ((r - 1.0) / alpha - 2.0 / alpha + 1.0)
    taper_vals = 0.5 * (1.0 + jnp.cos(taper_arg))

    aperture = jnp.where(flat_mask, 1.0, 0.0)
    aperture = jnp.where(taper_mask, taper_vals, aperture)
    return aperture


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

    phase = 2.0 * jnp.pi * (z / wavelength) * jnp.sqrt(jnp.maximum(arg, 0.0))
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


# --- FACTORY EXPORT / IMPORT FUNCTIONS ---

def export_discrete_phase_factory(filepath: str, phase_array: jnp.ndarray, x_coords: jnp.ndarray,
                                  y_coords: jnp.ndarray):
    """Packages a discrete phase array and an interpolator into a .npz file."""
    code_payload = """
def build_callable(data):
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    phase_array = data['phase']
    x_coords = data['x']
    y_coords = data['y']

    interpolator = RegularGridInterpolator(
        (y_coords, x_coords), phase_array, bounds_error=False, fill_value=0.0
    )

    def phase_func(X, Y):
        pts = np.stack([np.ravel(Y), np.ravel(X)], axis=-1)
        phases = interpolator(pts)
        return phases.reshape(np.shape(X))

    return phase_func
"""
    np.savez(
        filepath,
        phase=np.array(phase_array),
        x=np.array(x_coords),
        y=np.array(y_coords),
        evaluation_code=code_payload
    )
    print(f"[Factory] Exported discrete phase factory to: {filepath}")


def export_analytic_lens_factory(filepath: str, f_lens: float, wavelength: float):
    """
    Packages an analytic phase function (perfect lens) into a self-contained .npz file.
    Embeds a lightweight NumPy execution string so the target software evaluates
    the exact continuous mathematical function on demand.
    """
    code_payload = """
def build_callable(data):
    import numpy as np

    # Extract the physical parameters
    f_lens = float(data['f_lens'])
    wavelength = float(data['wavelength'])

    def phase_func(X, Y):
        # Calculate the exact hyperbolic phase using standard NumPy
        # phase = -(2 * pi / lambda) * (sqrt(X^2 + Y^2 + f^2) - f)
        return -(2.0 * np.pi / wavelength) * (np.sqrt(X**2 + Y**2 + f_lens**2) - f_lens)

    return phase_func
"""
    np.savez(
        filepath,
        f_lens=f_lens,
        wavelength=wavelength,
        evaluation_code=code_payload
    )
    print(f"[Factory] Exported analytic lens factory to: {filepath}")

 
def load_phase_factory(filepath: str):
    """A completely agnostic loader. Executes the embedded code payload."""
    data = dict(np.load(filepath, allow_pickle=True))
    code_str = str(data['evaluation_code'])

    namespace = {}
    exec(code_str, namespace)

    print(f"[Factory] Successfully loaded factory from: {filepath}")
    return namespace['build_callable'](data)


def run_simulation():
    # --- Parameters ---
    wavelength = 493.55e-9  # wavelength (meters)
    Nx, Ny = 2 ** 12, 2 ** 12  # Grid dimensions
    dx, dy = 0.1e-6, 0.1e-6  # pixel pitch

    # Lens & Aperture parameters
    radius = 0.155e-3  # aperture radius
    f_lens = 260e-6  # focal length
    tukey_alpha = 0.05
    z_prop = f_lens

    x, y, X, Y, fx, fy, FX, FY = generate_coordinates(Nx, Ny, dx, dy)
    aperture = tukey_circular_aperture(X, Y, radius, tukey_alpha)

    # 1. EXPORT: Package the analytic formula into the Factory payload
    # Notice we don't even calculate the field in JAX first! We just pass the parameters.
    factory_filepath = "2026-03-31_ionq_analytic_lens_factory.npz"
    export_analytic_lens_factory(factory_filepath, f_lens, wavelength)

    # 2. IMPORT: The GDS layout software loads the payload.
    # It receives a pure NumPy function that calculates the exact formula.
    get_phase_from_factory = load_phase_factory(factory_filepath)

    # 3. EVALUATE: The GDS script calls the function on whatever lattice it wants.
    # We convert the pure NumPy output back to a JAX array just for the JAX propagator.
    factory_lens_phase = jnp.array(get_phase_from_factory(X, Y))

    # Initial field using the FACTORY phase
    U_in = aperture * jnp.exp(1j * factory_lens_phase)

    # --- Check Sampling Numerically ---
    check_nyquist(U_in, dx, dy)

    # --- Propagation ---
    fast_propagate = jax.jit(angular_spectrum_propagate)
    U_out = fast_propagate(U_in, FX, FY, z_prop, wavelength)

    # --- Plotting ---
    extent = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]

    fig, axs = plt.subplots(2, 2, figsize=(10, 10))

    im0 = axs[0, 0].imshow(jnp.abs(U_in), extent=extent, origin='lower', cmap='viridis')
    axs[0, 0].set_title("Initial Amplitude")
    axs[0, 0].set_xlabel("x (m)")
    axs[0, 0].set_ylabel("y (m)")
    fig.colorbar(im0, ax=axs[0, 0])

    display_phase = jnp.angle(U_in) * aperture
    im1 = axs[0, 1].imshow(display_phase, extent=extent, origin='lower', cmap='hsv', vmin=-jnp.pi, vmax=jnp.pi)
    axs[0, 1].set_title("Initial Phase (Analytic Factory Output)")
    axs[0, 1].set_xlabel("x (m)")
    axs[0, 1].set_ylabel("y (m)")
    fig.colorbar(im1, ax=axs[0, 1])

    im2 = axs[1, 0].imshow(jnp.abs(U_out), extent=extent, origin='lower', cmap='viridis')
    axs[1, 0].set_title(f"Propagated Amplitude (z={z_prop}m)")
    axs[1, 0].set_xlabel("x (m)")
    axs[1, 0].set_ylabel("y (m)")
    fig.colorbar(im2, ax=axs[1, 0])

    im3 = axs[1, 1].imshow(jnp.angle(U_out), extent=extent, origin='lower', cmap='hsv', vmin=-jnp.pi, vmax=jnp.pi)
    axs[1, 1].set_title(f"Propagated Phase (z={z_prop}m)")
    axs[1, 1].set_xlabel("x (m)")
    axs[1, 1].set_ylabel("y (m)")
    fig.colorbar(im3, ax=axs[1, 1])

    plt.tight_layout()
    plt.show()

 
if __name__ == "__main__":
    run_simulation()