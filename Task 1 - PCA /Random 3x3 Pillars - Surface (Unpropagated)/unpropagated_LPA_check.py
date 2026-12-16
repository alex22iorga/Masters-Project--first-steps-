import numpy as np
import matplotlib.pyplot as plt

data = np.load("unpropagated_LPA_3x3_predicted_fields.npz", allow_pickle=True)

field_up = data["field_up"]      # (n_samples, Nx, Ny) complex, transmission-side near-field
field_down = data["field_down"]  # (n_samples, Nx, Ny) complex, reflection-side near-field
sample_names = data["sample_names"]

indices_to_plot = [0, 3, 5]  # arbitrary sample indices

# |field_up|
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(np.abs(field_up[idx]).T, origin="lower", cmap="viridis")
    ax.set_title(f"Sample {sample_names[idx]}")
fig.suptitle("|field_up| (transmission)")
fig.colorbar(im, ax=axes.ravel().tolist())
plt.show()

# phase(field_up)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(np.angle(field_up[idx]).T, origin="lower", cmap="twilight",
                   vmin=-np.pi, vmax=np.pi)
    ax.set_title(f"Sample {sample_names[idx]}")
fig.suptitle("phase(field_up)")
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-np.pi, 0, np.pi])
cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])
plt.show()

# |field_down|
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(np.abs(field_down[idx]).T, origin="lower", cmap="viridis")
    ax.set_title(f"Sample {sample_names[idx]}")
fig.suptitle("|field_down| (reflection)")
fig.colorbar(im, ax=axes.ravel().tolist())
plt.show()

# phase(field_down)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)
for ax, idx in zip(axes, indices_to_plot):
    im = ax.imshow(np.angle(field_down[idx]).T, origin="lower", cmap="twilight",
                   vmin=-np.pi, vmax=np.pi)
    ax.set_title(f"Sample {sample_names[idx]}")
fig.suptitle("phase(field_down)")
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-np.pi, 0, np.pi])
cbar.set_ticklabels([r'$-\pi$', '0', r'$\pi$'])
plt.show()
