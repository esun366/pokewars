# confident pseudo labels for test images and unlabeled-row train images, from a probs file
# test images never overlap labeled train images, so the local split stays clean
# usage: pseudo_all.py probs.npz out.npz [min_prob]
import sys, numpy as np
c = np.load("cache.npz"); P = np.load(sys.argv[1])["P"]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
pool = np.unique(np.concatenate([c["te1"], c["te2"], c["tr1"][c["id1"] < 0], c["tr2"][c["id1"] < 0]]))
Q = P[pool].astype(np.float32) ** 2; Q /= Q.sum(1, keepdims=True)  # sharpened, as in eval
conf, ids = Q.max(1), Q.argmax(1)
keep = conf >= thr
print(f"pool {len(pool)} kept {keep.sum()} ({keep.mean():.3f}) at sharpened prob >= {thr}", flush=True)
np.savez(sys.argv[2], img=pool[keep], id=ids[keep])
