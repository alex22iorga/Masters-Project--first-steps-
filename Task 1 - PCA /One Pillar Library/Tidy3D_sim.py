import tidy3d as td
import tidy3d.web as web
import numpy as np
import matplotlib.pyplot as plt
# Constants
wl = 0.49355
z_sub_injection = -0.2
z_mon_T = 0.93
h = 0.68
k_sub = (2 * np.pi * 1.4759) / wl
k_air = (2 * np.pi * 1.0) / wl
z_sub_travel = np.abs(z_sub_injection)
z_air_travel = z_mon_T - h

# Simulation list
sim_list = [
    {'task_id': 'sw-f842089d-a303-4001-948a-708aefbf653b0', 'variables': {'pillar_d': 0.07}},
    {'task_id': 'sw-0a132318-54da-4e52-aa9b-5a60a01c7d3f1', 'variables': {'pillar_d': 0.08111}},
    {'task_id': 'sw-115ca703-e7fb-45b1-b1d4-9fac51403da42', 'variables': {'pillar_d': 0.09222}},
    {'task_id': 'sw-fca95d3d-9c39-4b28-b4de-17ff328e02cf3', 'variables': {'pillar_d': 0.10333}},
    {'task_id': 'sw-cce317b0-9b1d-48ff-89b5-903c1a42f0ff4', 'variables': {'pillar_d': 0.11444}},
    {'task_id': 'sw-138a1a9a-f74b-4c54-9ddf-0c1a272b99a55', 'variables': {'pillar_d': 0.12556}},
    {'task_id': 'sw-ddc52995-c899-4cc3-a465-7eda6dbfb1f26', 'variables': {'pillar_d': 0.13667}},
    {'task_id': 'sw-34b69075-f1bb-4552-b25b-5abf309469c77', 'variables': {'pillar_d': 0.14778}},
    {'task_id': 'sw-274957c1-2355-462e-9ccd-992c614fbbd18', 'variables': {'pillar_d': 0.15889}},
    {'task_id': 'sw-7bc2a2bf-d833-4061-ad90-b3c1dcb340719', 'variables': {'pillar_d': 0.17}},
]

pillar_ds = []
transmittances = []
phases = []

# Load each sweep result, extract & de-embed the physics
for id, sim in enumerate(sim_list):
    task_id = sim['task_id']
    variables = sim['variables']
    pillar_d = variables['pillar_d']

    var_strings = [f"{key}_{value}" for key, value in variables.items()]
    filename = f"./sim_{id}_{'_'.join(var_strings)}.hdf5"

    sim_data = web.load(task_id, path=filename, verbose=False)

    # Extract the Transmission Diffraction Monitor data
    t_complex = sim_data["T_diff_sweep_tr_monitor_diff_0"].amps.sel(orders_x=0, orders_y=0, polarization='p').values[0]

    # Sanity check from the flux monitor
    t_flux_total = sim_data["T_flux_sweep_tr_monitor_flux_0"].flux.values[0]

    power_diffraction = np.abs(t_complex) ** 2
    raw_phase = np.angle(t_complex)

    # De-embed spatial distances and formalism
    de_embedded_phase = raw_phase - (k_sub * z_sub_travel) - (k_air * z_air_travel) - (np.pi / 2)

    # Wrap to [-pi, pi]
    de_embedded_phase = (de_embedded_phase + np.pi) % (2 * np.pi) - np.pi

    print("-" * 40)
    print(f"pillar_d: {pillar_d}")
    print(f"Flux Monitor Transmittance: {t_flux_total:.4f}")
    print(f"Diffraction Transmittance:  {power_diffraction:.4f}")
    print(f"RCWA-Equivalent Phase:      {de_embedded_phase:.4f} radians")
    print("-" * 40)

    pillar_ds.append(pillar_d)
    transmittances.append(power_diffraction)
    phases.append(de_embedded_phase)

# Sort by pillar diameter and unwrap the phase
order = np.argsort(pillar_ds)
pillar_ds = np.array(pillar_ds)[order]
transmittances = np.array(transmittances)[order]
phases = np.unwrap(np.array(phases)[order])


# Plot
fig, ax1 = plt.subplots(figsize=(8, 5.5))

color_phase = "tab:blue"
color_trans = "tab:red"

ax1.plot(pillar_ds, phases, marker='o', linestyle='-', color=color_phase, markersize=8)
ax1.set_xlabel("Pillar Diameter (um)")
ax1.set_ylabel("Relative Phase (radians)", color=color_phase)
ax1.tick_params(axis='y', labelcolor=color_phase)

ax2 = ax1.twinx()
ax2.plot(pillar_ds, transmittances, marker='x', linestyle='--', color=color_trans, markersize=8)
ax2.set_ylabel("Transmittance", color=color_trans)
ax2.tick_params(axis='y', labelcolor=color_trans)
ax2.set_ylim(0, 1.05)

plt.title("FDTD Phase Dispersion & Transmittance")
fig.tight_layout()
plt.savefig("fdtd_phase_transmittance_raw.png", dpi=150)
plt.show()


# Subtract piston, then manually wrap to [-pi, pi]
phases_norm = phases - phases[0]
phases_norm = (phases_norm + np.pi) % (2 * np.pi) - np.pi

# Plot
fig, ax1 = plt.subplots(figsize=(8, 5.5))

color_phase = "tab:blue"
color_trans = "tab:red"

ax1.plot(pillar_ds, phases_norm, marker='o', linestyle='-', color=color_phase, markersize=8)
ax1.set_xlabel("Pillar Diameter (um)")
ax1.set_ylabel("Relative Phase (radians)", color=color_phase)
ax1.tick_params(axis='y', labelcolor=color_phase)

ax2 = ax1.twinx()
ax2.plot(pillar_ds, transmittances, marker='x', linestyle='--', color=color_trans, markersize=8)
ax2.set_ylabel("Transmittance", color=color_trans)
ax2.tick_params(axis='y', labelcolor=color_trans)
ax2.set_ylim(0, 1.05)

plt.title("FDTD Phase Dispersion & Transmittance")
fig.tight_layout()
plt.savefig("fdtd_phase_transmittance_normalized.png", dpi=150)
plt.show()
