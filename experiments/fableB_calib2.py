# shapes of the sharpening step, end to end on a saved ensemble (default: 7 models with near16 on held-out rows):
# (a) tail-keeping mixture (1 - eps) * norm(P^s) + eps * norm(P^t); (b) power that depends on the image's max prob
# usage: fableB_calib2.py SCRATCH [ens.npy]
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]; E = torch.tensor(np.load(sys.argv[2] if len(sys.argv) > 2 else S + "/ens7_near16_hold.npy").astype(np.float32))[:, 1:]; E /= E.sum(1, keepdim=True)
rowA = np.random.RandomState(1).rand(n) < 0.5; f = lambda e, m: 100 * (1 - np.sqrt(e[m].mean()) / 4.382900214041612)
def nrm(P): return P / P.sum(1, keepdim=True)
def run(Q, tag, ref=None):
    v, i = Q.topk(20, 1); p, mp, cf = soft(v, i + 1); e = (np.clip(p[:n], 0, 10) - yy) ** 2
    print(f"{tag}: all {f(e, np.ones(n, bool)):.2f} half A {f(e, rowA):.2f} half B {f(e, ~rowA):.2f}" + ("" if ref is None else "  vs power 2: %.2f (%.2f to %.2f)" % boot(ref, e)), flush=True); return e
P2 = nrm(E ** 2); e0 = run(P2, "power 2")
for t in (1.0, 0.5):
    Pt = nrm(E ** t)
    for eps in (0.02, 0.05, 0.1, 0.2): run((1 - eps) * P2 + eps * Pt, f"mixture eps {eps} tail power {t}", e0)
P3 = nrm(E ** 3)
for eps in (0.1, 0.3): run((1 - eps) * P3 + eps * E, f"power 3 with eps {eps} of power 1", e0)
mx = E.max(1, keepdim=True).values
for lo, hi_, g in ((1.0, 2.0, 1), (1.5, 2.5, 1), (1.0, 3.0, 1), (1.0, 2.5, 2), (2.5, 1.5, 1), (3.0, 2.0, 1), (1.5, 2.0, 4)):
    run(nrm(E ** (lo + (hi_ - lo) * mx ** g)), f"power {lo} at max prob 0 to {hi_} at max prob 1 (max prob ** {g})", e0)
