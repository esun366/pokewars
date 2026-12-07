# view selection in the identity neighbourhood (cache from fableB_views2.py): greedy forward selection of flip pairs by truth nll
# summed over models, picked on one half of the held-out images and scored on the other; then end to end for chosen sets
# usage: fableB_tta3.py SCRATCH s191,s51,s9
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S, tags = sys.argv[1], sys.argv[2].split(","); names = list(np.load(S + "/hold2.npz")["names"]); nb = len(names) // 2; base = [nm[3:] or "id" for nm in names[:nb]]
nh = len(hi); yt = torch.tensor(hid).long(); half = np.random.RandomState(0).rand(nh) < 0.5; dec = np.load(S + "/dec.npy")
L = {t: np.load(f"{S}/views2_{t}.npy", mmap_mode="r") for t in tags}
def pv(t, v): return torch.tensor(np.asarray(L[t][v]).astype(np.float32)).softmax(1)
# truth prob per model, flip pair, image
PT = torch.zeros(len(tags), nb, nh); OK = np.zeros((len(tags), nb))
for a, t in enumerate(tags):
    for b in range(nb):
        p = (pv(t, b) + pv(t, b + nb)) / 2; PT[a, b] = p[torch.arange(nh), yt]; OK[a, b] = (p.argmax(1) == yt).float().mean()
print("flip pair alone, top-1 per model:"); [print(f"  {base[b]:22s} " + " ".join("%.2f" % (100 * OK[a, b]) for a in range(len(tags)))) for b in range(nb)]
def greedy(m, steps=16):
    m = torch.tensor(m); acc = torch.zeros(len(tags), int(m.sum())); ch = []; best = 1e9
    for k in range(steps):
        sc = [-(((acc + PT[:, b][:, m]) / (k + 1)).clamp(min=1e-6).log()).mean().item() for b in range(nb)]; b = int(np.argmin(sc))
        if sc[b] > best - 2e-5: break
        best = sc[b]; ch.append(b); acc += PT[:, b][:, m]
    return ch
def pooled(w):  # w: weight per flip pair -> probs per model
    out = []
    for t in tags:
        acc = torch.zeros(nh, 1026)
        for b in np.where(w)[0]: acc += w[b] * (pv(t, b) + pv(t, b + nb)) / 2
        out.append(acc / w.sum())
    return out
def rep(tag, w):
    R = pooled(np.asarray(w, float)); M = sum(R) / len(R); f = lambda P, m: 100 * (P.argmax(1) == yt)[torch.tensor(m)].float().mean()
    print(f"{tag}: " + " | ".join("%.2f (%.2f / %.2f)" % (f(P, np.ones(nh, bool)), f(P, half), f(P, ~half)) for P in R + [M]) + " | nll of model mean %.4f" % -M[torch.arange(nh), yt].clamp(min=1e-6).log().mean() + " | deciles " + " ".join("%.1f" % f(M, dec == d) for d in range(4)), flush=True); return R
W = lambda *bs: np.bincount([base.index(b) for b in bs], minlength=nb)
print("top-1 all (half A / half B) per model " + ", ".join(tags) + " and model mean")
SETS = {"flip": W("id"), "near16": W("id", "r10", "r-10", "z0.9", "b0.6", "c0.8", "r15_z0.9", "r-15_z0.9")}
cA, cB, cAll = greedy(half), greedy(~half), greedy(np.ones(nh, bool))
SETS["greedy on A"] = np.bincount(cA, minlength=nb); SETS["greedy on B"] = np.bincount(cB, minlength=nb); SETS["greedy on all"] = np.bincount(cAll, minlength=nb)
for k in ("greedy on A", "greedy on B", "greedy on all"): print(k, [(base[b], int(SETS[k][b])) for b in np.where(SETS[k])[0]])
SETS["union of A and B picks, weight 1"] = ((SETS["greedy on A"] + SETS["greedy on B"]) > 0).astype(int)
SETS["near20: near16 + c0.8_z0.9, b0.6_z0.9"] = SETS["near16"] + W("c0.8_z0.9", "b0.6_z0.9")
SETS["soft24: z0.9 b0.6 c0.8 and their pairs with r+-10, z0.9"] = W("id", "z0.9", "b0.6", "c0.8", "r10_z0.9", "r-10_z0.9", "b0.6_z0.9", "b0.6_r10", "b0.6_r-10", "c0.8_z0.9", "c0.8_r10", "c0.8_r-10")
SETS["all 32 pairs"] = np.ones(nb, int)
RES = {k: rep(k, w) for k, w in SETS.items()}
FILE = {"s191": "probs_s191_split_locfit2.npz", "s9": "probs_s9_split_c45local.npz"}; et = [t for t in tags if t in FILE]
P0 = sum(np.load(FILE[t])["P"].astype(np.float32) for t in et) / len(et)
def e2e(k):
    P = P0.copy(); P[hi] = (sum(RES[k][tags.index(t)] for t in et) / len(et)).numpy(); best = None
    for sh in (1.5, 2.0, 2.5):
        v, i = topk(P, sh); p, mp, cf = soft(v, i); s, e = score(p, mp, f"{'+'.join(et)} {k} sharp {sh}")
        if best is None or s > best[0]: best = (s, e)
    return best
s0, e0 = e2e("near16")
for k in SETS:
    if k not in ("near16",): s, e = e2e(k); print("  gain over near16 %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
