# ablation of near16 and per-model view sets, end to end on s191+s9 (held-out rows spliced; cache from fableB_views2.py)
# usage: fableB_tta4.py SCRATCH
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]; tags = ["s191", "s9"]; names = list(np.load(S + "/hold2.npz")["names"]); nb = len(names) // 2; base = [nm[3:] or "id" for nm in names[:nb]]
L = {t: np.load(f"{S}/views2_{t}.npy", mmap_mode="r") for t in tags}
PV = {t: [None] * nb for t in tags}
def pair(t, b):
    if PV[t][b] is None: PV[t][b] = ((torch.tensor(np.asarray(L[t][b]).astype(np.float32)).softmax(1) + torch.tensor(np.asarray(L[t][b + nb]).astype(np.float32)).softmax(1)) / 2).half()
    return PV[t][b].float()
pool = lambda t, bs: sum(pair(t, base.index(b)) for b in bs) / len(bs)
N16 = ["id", "r10", "r-10", "z0.9", "b0.6", "c0.8", "r15_z0.9", "r-15_z0.9"]
SETS = {"near16": (N16, N16), "id r+-10 (6)": (N16[:3],) * 2, "+ z0.9 (8)": (N16[:4],) * 2, "+ b0.6 (10)": (N16[:5],) * 2, "+ c0.8 (12)": (N16[:6],) * 2,
        "near16 without b0.6": ([b for b in N16 if b != "b0.6"],) * 2, "near16 without c0.8": ([b for b in N16 if b != "c0.8"],) * 2, "near16 without z0.9": ([b for b in N16 if b != "z0.9"],) * 2,
        "near16 without r+-15_z0.9, with r+-10_z0.9": (N16[:6] + ["r10_z0.9", "r-10_z0.9"],) * 2,
        "per model: s9 drops b0.6": (N16, [b for b in N16 if b != "b0.6"]), "per model: s9 swaps b0.6 for c0.8_r+-10": (N16, [b for b in N16 if b != "b0.6"] + ["c0.8_r10", "c0.8_r-10"]),
        "near16 + r+-5, z0.95, b0.4 (24)": (N16 + ["r5", "r-5", "z0.95", "b0.4"],) * 2, "near16 + c0.8_r+-10 (20)": (N16 + ["c0.8_r10", "c0.8_r-10"],) * 2}
P0 = sum(np.load(f)["P"].astype(np.float32) for f in ("probs_s191_split_locfit2.npz", "probs_s9_split_c45local.npz")) / 2; e0 = None
for k, (a, b) in SETS.items():
    P = P0.copy(); P[hi] = ((pool("s191", a) + pool("s9", b)) / 2).numpy(); best = None; line = []
    for sh in (1.5, 2.0, 2.5):
        v, i = topk(P, sh); p, mp, cf = soft(v, i); s, e = score(p); line.append("%.2f" % s)
        if best is None or s > best[0]: best = (s, e)
    if e0 is None: e0 = best[1]
    print(f"{k}: top-1 {(P[hi].argmax(1) == hid).mean():.4f} score at sharp 1.5 / 2 / 2.5: {' / '.join(line)} | vs near16 %.2f (%.2f to %.2f)" % boot(e0, best[1]), flush=True)
