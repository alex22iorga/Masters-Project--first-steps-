import os
import time
import zipfile

import numpy as np
import pandas as pd

from CDA_physics_v2 import (
    green_xx,
    green_xy,
    _lattice_image_offsets_um,
    PILLAR_POS_UM,
    DZ_MONITOR_UM,
    LATTICE_PERIOD_UM,
    solve_dipoles_batch,
    field_at_points,
    load_real_t_of_d,
)

WL_UM = 0.49355          # must match CDA_physics_v2.py's __main__ / LPA_Gaussian.py's wavelength=493.55nm
PIXELS_PER_PITCH = 128   # must match LPA_Gaussian.py's build_stairstep_field default
GRID_SIZE = 3 * PIXELS_PER_PITCH  # 384, same native grid as LPA_3x3_predicted_fields.npz
KERNEL_N_RINGS = 64      # same as CDA_physics_v2.propagation_kernel's default
KERNEL_ROW_CHUNK = 8     # grid rows processed per pillar per chunk -- keeps each
                          # (chunk_rows, GRID_SIZE, n_images) array to 0.4-0.8GB;
                          # lower this if memory is still tight, raise it for speed
SAMPLE_CHUNK = 50        # samples per field_at_points()/memmap-write chunk


def load_random_diameters_nm(zip_filename="batch_sweep_3x3matrix.zip"):
    """Same Sobol samples as Tidy3D.py / LPA_Gaussian.py -- loads from the same zip so the
    CDA and LPA reference fields are computed for identical samples."""
    with zipfile.ZipFile(zip_filename, "r") as zipf:
        with zipf.open("diameters.csv") as f:
            diameters_df = pd.read_csv(f)
    sample_names = diameters_df["sample"].to_numpy()
    pillar_cols = [f"pillar_{i}" for i in range(9)]
    diameters_nm = diameters_df[pillar_cols].to_numpy() * 1000.0
    return sample_names, diameters_nm


def propagation_kernel_tiled(x_um, y_um, wl_um, dz_um=DZ_MONITOR_UM, n_rings=KERNEL_N_RINGS,
                              near_field_only=True, row_chunk=KERNEL_ROW_CHUNK):
    """Same result as CDA_physics_v2.propagation_kernel(), built in row-chunks
    of the (Nx,Ny) grid instead of one big broadcast. Returns
    (kernel_xx, kernel_xy), like propagation_kernel()."""
    offsets = _lattice_image_offsets_um(n_rings)
    x_um = np.asarray(x_um, dtype=float)
    y_um = np.asarray(y_um, dtype=float)
    Nx, Ny = x_um.shape[0], y_um.shape[0]
    kernel_xx = np.empty((9, Nx, Ny), dtype=complex)
    kernel_xy = np.empty((9, Nx, Ny), dtype=complex)
    for i in range(9):
        for row0 in range(0, Nx, row_chunk):
            row1 = min(row0 + row_chunk, Nx)
            X, Y = np.meshgrid(x_um[row0:row1], y_um, indexing="ij")
            dx = (X - PILLAR_POS_UM[i, 0])[..., None] + offsets[:, 0]
            dy = (Y - PILLAR_POS_UM[i, 1])[..., None] + offsets[:, 1]
            kernel_xx[i, row0:row1] = green_xx(dx, dy, wl_um, dz=dz_um,
                                                near_field_only=near_field_only).sum(axis=-1)
            kernel_xy[i, row0:row1] = green_xy(dx, dy, wl_um, dz=dz_um,
                                                near_field_only=near_field_only).sum(axis=-1)
    return kernel_xx, kernel_xy


if __name__ == "__main__":
    t_start = time.time()

    # 1. Load the same diameter samples LPA_Gaussian.py/Tidy3D.py use.
    sample_names, diameters_nm = load_random_diameters_nm()
    n_samples = diameters_nm.shape[0]
    print(f"Loaded {n_samples} samples", flush=True)

    # 2. Solve the coupled-dipole system for every sample at once -- cheap:
    # a batched 18x18 linear solve, not the expensive part of this pipeline.
    t_of_d = load_real_t_of_d()
    # (n_samples, 18) complex: [p_x_1..9, p_y_1..9]
    p_all = solve_dipoles_batch(diameters_nm, t_of_d, WL_UM)
    # p_all = solve_dipoles_batch(diameters_nm, t_of_d, WL_UM, include_self_image=False)
    t_solve = time.time()
    print(f"Solved coupled-dipole system for all samples. [{t_solve - t_start:.1f}s]", flush=True)

    # 3. Build the propagation kernel ONCE (geometry-only, independent of
    # diameters) -- tiled over grid rows to stay memory-safe.
    lattice_half = LATTICE_PERIOD_UM / 2
    dx_pix = LATTICE_PERIOD_UM / GRID_SIZE
    grid_um = np.linspace(-lattice_half, lattice_half, GRID_SIZE, endpoint=False) + dx_pix / 2
    # ^ pixel centers over the full supercell -- same sampling convention as
    # LPA_Gaussian.py's build_stairstep_field (pixel-center, not endpoint-inclusive)
    kernel = propagation_kernel_tiled(grid_um, grid_um, WL_UM)
    t_kernel = time.time()
    print(f"Built propagation kernel on a {GRID_SIZE}x{GRID_SIZE} grid. [{t_kernel - t_solve:.1f}s]", flush=True)

    # 4. Field at every monitor point, per sample, chunked into a disk-backed
    # memmap -- the full (n_samples, GRID_SIZE, GRID_SIZE) result (~19GB at
    # 8192 samples) doesn't fit in RAM, same reasoning as LPA_Gaussian.py's own
    # field memmaps.
    tmp_path = "cda_up_fields.tmp.npy"
    cda_up_fields = np.lib.format.open_memmap(
        tmp_path, mode="w+", dtype=np.complex128, shape=(n_samples, GRID_SIZE, GRID_SIZE)
    )
    n_chunks = 0
    for start in range(0, n_samples, SAMPLE_CHUNK):
        end = min(start + SAMPLE_CHUNK, n_samples)
        cda_up_fields[start:end] = field_at_points(p_all[start:end], kernel)
        n_chunks += 1
        if n_chunks % 5 == 0 or end == n_samples:
            cda_up_fields.flush()
            print(f"  Propagated {end}/{n_samples} samples...", flush=True)

    t_field = time.time()
    print(f"Computed CDA up-monitor fields for {n_samples} samples. [{t_field - t_kernel:.1f}s]", flush=True)

    # 5. Save results, mirroring LPA_3x3_predicted_fields.npz's schema minus
    # field_down and dz_down_nm (CDA_physics_v2 is up-monitor-only, E_x-valued).
    out_filename = "CDA_3x3_predicted_fields.npz"
    # out_filename = "CDA_3x3_predicted_fields_no_self_image.npz"
    np.savez(
        out_filename,
        sample_names=sample_names,
        diameters_nm=diameters_nm,
        field_up=cda_up_fields,
        x_nm=grid_um * 1000.0,
        y_nm=grid_um * 1000.0,
        wavelength=WL_UM * 1000.0,
        dz_up_nm=DZ_MONITOR_UM * 1000.0,
    )
    print(f"Saved CDA-predicted up-monitor fields to {out_filename}")

    del cda_up_fields
    os.remove(tmp_path)
