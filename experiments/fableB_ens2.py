# end to end with held-out rows re-predicted under a recipe for every ensemble member (other images keep the files' probs)
# usage: fableB_ens2.py SCRATCH PREFIX      (reads SCRATCH/PREFIX_<tag>.npz from fableB_pred.py)
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S, PRE = sys.argv[1], sys.argv[2]
FILE = {"s191": "probs_s191_split_locfit2.npz", "s151": "probs_s151_split_locr6.npz", "s9": "probs_s9_split_c45local.npz", "s0": "probs_s0_split.npz", "e2e": "probs_e2e_e2er4.npz", "s10": "probs_s10_split_c45wsl.npz", "s192": "probs_s192_split_locfit2b.npz"}
def run(P, tag):
    best = None
    for sh in (1.5, 2.0, 2.5):
        v, i = topk(P, sh); p, mp, cf = soft(v, i); s, e = score(p, mp, f"{tag} | top-1 {(P[hi].argmax(1) == hid).mean():.4f} sharp {sh}")
        if best is None or s > best[0]: best = (s, e)
    return best
A = np.zeros((389600, 1026), np.float32); N = np.zeros((389600, 1026), np.float32)
for k, (t, f) in enumerate(FILE.items()):
    P = np.load(f)["P"].astype(np.float32); z = np.load(f"{S}/{PRE}_{t}.npz"); Q = P.copy(); Q[z["img"]] = z["P"].astype(np.float32)
    print(f"{t}: held-out top-1 file {(P[hi].argmax(1) == hid).mean():.4f} -> {PRE} {(Q[hi].argmax(1) == hid).mean():.4f}", flush=True); A += P; N += Q
    if k == 5:
        s0, e0 = run(A / 6, "6 models, files"); s, e = run(N / 6, f"6 models, {PRE}"); print("  gain (best sharp each) %.2f, 95%% interval %.2f to %.2f" % boot(e0, e), flush=True)
        o0, o1 = A[hi].argmax(1) == hid, N[hi].argmax(1) == hid; print("  images fixed %d broke %d" % ((o1 & ~o0).sum(), (~o1 & o0).sum()))
s0, e0 = run(A / 7, "7 models, files"); s, e = run(N / 7, f"7 models, {PRE}"); print("  gain (best sharp each) %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
o0, o1 = A[hi].argmax(1) == hid, N[hi].argmax(1) == hid; print("  images fixed %d broke %d" % ((o1 & ~o0).sum(), (~o1 & o0).sum()))
np.save(f"{S}/ens7_{PRE}.npy", (N / 7).astype(np.float16))
