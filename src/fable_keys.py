import numpy as np, glob
for f in ["cache.npz","split.npz","mapping.npz","pseudo_pairs_split.npz","pseudo_r3.npz","probs_s0_split.npz","p_small_c45local.npz","probs_s10_split_c45wsl.npz","probs_ens_local.npz","probs_s9_split_c45local.npz"]:
    z = np.load(f)
    print(f, {k: (z[k].shape, z[k].dtype) for k in z.files}, flush=True)
