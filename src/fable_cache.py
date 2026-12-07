# subset the big probs files into the scratch dir: per-model probs on the held-out images,
# and the 3-model mean on all images
import numpy as np, sys
out = sys.argv[1]; hold = np.load("split.npz")["hold_img"]
names = ["probs_s0_split.npz", "p_small_c45local.npz", "probs_s10_split_c45wsl.npz", "probs_s9_split_c45local.npz", "probs_ens_local.npz"]
ens = None; H = {}
for k, f in enumerate(names):
    z = np.load(f); P = z["P"]
    if "hold_img" in z.files: print(f, "hold matches split:", np.array_equal(z["hold_img"], hold))
    H["m%d" % k] = P[hold]
    print(f, "rowsum mean", P[:2000].astype(np.float32).sum(1).mean(), flush=True)
    if k < 3:
        if ens is None: ens = P.astype(np.float32)
        else: ens += P
    del P, z
ens /= 3
np.savez(out + "/hold_probs.npz", hold=hold, **H)
np.save(out + "/ens3_all.npy", ens.astype(np.float16))
