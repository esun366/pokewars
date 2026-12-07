# one model, three versions of its probs, end to end: old file, held-out rows on near16, every image on near16
# usage: fableB_full.py OLD.npz HOLD_NEAR16.npz FULL_NEAR16.npz
import sys, numpy as np
sys.path.insert(0, "src")
from fableB_soft import *
old = np.load(sys.argv[1])["P"].astype(np.float32); z = np.load(sys.argv[2]); full = np.load(sys.argv[3])["P"].astype(np.float32)
sp = old.copy(); sp[z["img"]] = z["P"].astype(np.float32); print("max abs diff, my near16 vs the full file on held-out rows: %.4f" % np.abs(sp[hi] - full[hi]).max())
def run(P, tag):
    v, i = topk(P); p, mp, cf = soft(v, i); return score(p, mp, f"{tag} | top-1 {(P[hi].argmax(1) == hid).mean():.4f}")
s0, e0 = run(old, "old file"); s1, e1 = run(sp, "held-out rows on near16"); s2, e2 = run(full, "every image on near16")
print("held-out only vs old: %.2f (%.2f to %.2f)" % boot(e0, e1)); print("every image vs old: %.2f (%.2f to %.2f)" % boot(e0, e2)); print("every image vs held-out only: %.2f (%.2f to %.2f)" % boot(e1, e2))
