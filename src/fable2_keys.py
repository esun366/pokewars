import numpy as np
for f in ["masks.npz", "trust.npz"]:
    z = np.load(f); print(f, {k: (z[k].shape, z[k].dtype) for k in z.files})
z = np.load("masks.npz"); print(np.bincount(z["dex0"]).min(), np.bincount(z["dex0"]).max(), z["mask"].max(), [k for k in z.files])
for k in z.files:
    if z[k].ndim == 1: print(k, z[k][:8])
