# greedy extension of near16 by the end-to-end score itself (s191+s9, held-out rows spliced, sharp 2): candidates are flip pairs
# from both view caches; picked on half the val rows, reported on the other half
# usage: fableB_tta5.py SCRATCH
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]; tags = ["s191", "s9"]
n1 = list(np.load(S + "/hold.npz")["names"]); n2 = list(np.load(S + "/hold2.npz")["names"])
C1 = ["r15", "r-15", "r20", "r-20", "r30", "r-30", "z0.8", "z1.1", "c1.3", "med3", "r15_z1.1", "r-15_z1.1", "s2_0", "s-2_0", "s0_2", "s0_-2"]
src = {("1:" + b): (1, n1.index("f0_" + b), n1.index("f1_" + b)) for b in C1}
for k, nm in enumerate(n2[:len(n2) // 2]): src["2:" + (nm[3:] or "id")] = (2, k, k + len(n2) // 2)
L = {(t, c_): np.load(f"{S}/views{'' if c_ == 1 else '2'}_{t}.npy", mmap_mode="r") for t in tags for c_ in (1, 2)}
sm = lambda a: torch.tensor(np.asarray(a).astype(np.float32)).softmax(1)
def pair(name):  # mean over the two models and the two flips, held-out images
    c_, a, b = src[name]; return (sum(sm(L[(t, c_)][a]) + sm(L[(t, c_)][b]) for t in tags) / 4).half()
PV = {k: pair(k) for k in src}; print("candidates", len(PV), flush=True)
P0 = sum(np.load(f)["P"].astype(np.float32) for f in ("probs_s191_split_locfit2.npz", "probs_s9_split_c45local.npz")) / 2; v0, i0 = topk(P0); del P0
hit = torch.tensor(hi).long(); rs = np.random.RandomState(1); rowA = rs.rand(n) < 0.5
def ev(Ph):
    Q = Ph[:, 1:] ** 2; Q /= Q.sum(1, keepdim=True); v, i = Q.topk(20, 1); vv, ii = v0.clone(), i0.clone(); vv[hit] = v; ii[hit] = i + 1
    p, mp, cf = soft(vv, ii); e = (np.clip(p[:n], 0, 10) - yy) ** 2; f = lambda m: 100 * (1 - np.sqrt(e[m].mean()) / 4.382900214041612); return f(rowA), f(~rowA), f(np.ones(n, bool))
N16 = ["2:id", "2:r10", "2:r-10", "2:z0.9", "2:b0.6", "2:c0.8", "2:r15_z0.9", "2:r-15_z0.9"]
for sel, nm in ((0, "pick on row half A"), (1, "pick on row half B")):
    cur = list(N16); acc = sum(PV[k].float() for k in cur); s = ev(acc / len(cur)); print(f"{nm}: near16 scores A / B / all: %.2f / %.2f / %.2f" % s, flush=True)
    for step in range(4):
        res = {k: ev((acc + PV[k].float()) / (len(cur) + 1)) for k in PV}; k = max(res, key=lambda q: res[q][sel])
        if res[k][sel] <= s[sel] + 0.02: print("  no candidate adds 0.02; stop"); break
        s = res[k]; cur.append(k); acc += PV[k].float(); print(f"  add {k}: A / B / all %.2f / %.2f / %.2f" % s, "| best five on the picking half:", sorted(((round(r[sel], 2), q) for q, r in res.items()), reverse=True)[:5], flush=True)
