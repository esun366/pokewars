# baseline check of the harness: 6-model mean should give 79.19; also saves the 6-model mean and sharp / top-k / rounds sweeps
# usage: fableB_base.py SCRATCH
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]
print("val-row images all held out:", np.isin(c["tr1"][lab][vr], hi).all() and np.isin(c["tr2"][lab][vr], hi).all(), "| held-out images in val rows:", np.isin(hi, np.concatenate([c["tr1"][lab][vr], c["tr2"][lab][vr]])).mean())
im, cnt = np.unique(np.concatenate([c["tr1"][lab][vr], c["tr2"][lab][vr]]), return_counts=True); print("val-row images appearing in 1 / 2 / 3 val rows:", [(cnt == k).sum() for k in (1, 2, 3)])
E = 0
for f in FILES6: E = E + np.load(f)["P"].astype(np.float32) / len(FILES6)
np.save(S + "/ens6.npy", E.astype(np.float16)); print("ens6 top-1 %.4f" % (E[hi].argmax(1) == hid).mean())
t = time.time(); v, i = topk(E); p, mp, cf = soft(v, i); s0, e0 = score(p, mp, "ens6 sharp 2 k 20"); print("seconds per soft run %.0f" % (time.time() - t))
for sh in (1.5, 2.5, 3.0):
    v, i = topk(E, sh); p, mp, cf = soft(v, i); score(p, mp, f"ens6 sharp {sh}")
for r in (1, 5):
    v, i = topk(E); p, mp, cf = soft(v, i, rounds=r); score(p, mp, f"ens6 rounds {r}")
v, i = topk(E, 2.0, 12); p, mp, cf = soft(v, i); score(p, mp, "ens6 k 12")
v, i = topk(E, 2.0, 28); p, mp, cf = soft(v, i); score(p, mp, "ens6 k 28")
