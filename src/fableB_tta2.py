# compact tta recipes across models: held-out top-1 per model and for the model mean, then end to end with the held-out rows spliced
# into the models' probs files (other images keep the file's probs). usage: fableB_tta2.py SCRATCH
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]; names = list(np.load(S + "/hold.npz")["names"]); dec = np.load(S + "/dec.npy"); yt = torch.tensor(hid).long(); nh = len(hi)
half = np.random.RandomState(0).rand(nh) < 0.5
fl = lambda base: [names.index(f"f{f}_{b}") for f in (0, 1) for b in base]
SETS = {"small (14)": fl(["r0", "r15", "r-15", "r30", "r-30", "z0.9", "z1.1"]),
        "near8": fl(["r0", "r10", "r-10", "z0.9"]), "near12": fl(["r0", "r10", "r-10", "z0.9", "blur0.6", "c0.8"]),
        "near16": fl(["r0", "r10", "r-10", "z0.9", "blur0.6", "c0.8", "r15_z0.9", "r-15_z0.9"]),
        "near24": fl(["r0", "r10", "r-10", "z0.9", "blur0.6", "c0.8", "r15_z0.9", "r-15_z0.9", "s2_0", "s-2_0", "s0_2", "s0_-2"]),
        "near32": fl(["r0", "r10", "r-10", "r15", "r-15", "r20", "r-20", "z0.9", "blur0.6", "c0.8", "c1.3", "r15_z0.9", "r-15_z0.9", "s2_0", "s-2_0", "s0_2"]),
        "all (64)": list(range(len(names)))}
def pooled(tag):
    L = np.load(f"{S}/views_{tag}.npy", mmap_mode="r"); out = {}
    acc = {(k, g): torch.zeros(nh, 1026) for k in SETS for g in (0, 1, 3)}; wsum = {key: torch.zeros(nh, 1) for key in acc}
    for v in range(len(names)):
        ks = [k for k in SETS if v in SETS[k]]
        if not ks: continue
        p = torch.tensor(np.asarray(L[v]).astype(np.float32)).softmax(1); mx = p.max(1, keepdim=True).values
        for k in ks:
            for g in (0, 1, 3): w = mx ** g; acc[(k, g)] += w * p; wsum[(k, g)] += w
    return {key: acc[key] / wsum[key] for key in acc}
tags = sys.argv[2].split(","); R = {t: pooled(t) for t in tags}
rep = lambda P: "%.2f (%.2f / %.2f) nll %.4f" % (100 * (P.argmax(1) == yt).float().mean(), 100 * (P.argmax(1) == yt)[half].float().mean(), 100 * (P.argmax(1) == yt)[~half].float().mean(), -P[torch.arange(nh), yt].clamp(min=1e-6).log().mean())
print("recipe | weight power | " + " | ".join(tags) + " | mean of models   [top-1 (half A / half B) nll]")
for k in SETS:
    for g in (0, 1, 3):
        M = sum(R[t][(k, g)] for t in tags) / len(tags); print(f"{k} | {g} | " + " | ".join(rep(R[t][(k, g)]) for t in tags) + " | " + rep(M), flush=True)
b = sum(R[t][("small (14)", 0)] for t in tags) / len(tags); ob = (b.argmax(1) == yt).numpy()
for key in (("near16", 3), ("near24", 3), ("near32", 3), ("all (64)", 3)):
    M = sum(R[t][key] for t in tags) / len(tags); o = (M.argmax(1) == yt).numpy()
    print(key, "model mean vs small: fixed %d broke %d; deciles %s (small %s)" % ((o & ~ob).sum(), (~o & ob).sum(), " ".join("%.1f" % (100 * o[dec == d].mean()) for d in range(10)), " ".join("%.1f" % (100 * ob[dec == d].mean()) for d in range(10))))
torch.save({t: {f"{k}|{g}": v.half() for (k, g), v in R[t].items() if k != "small (14)" or g == 0} for t in tags}, S + "/tta2_hold.pt")
# end to end: models with a probs file
FILE = {"s191": "probs_s191_split_locfit2.npz", "s9": "probs_s9_split_c45local.npz"}; et = [t for t in tags if t in FILE]
if et:
    P0 = sum(np.load(FILE[t])["P"].astype(np.float32) for t in et) / len(et)
    print("file probs vs my small on held-out rows, max abs diff per model:", [float(np.abs(np.load(FILE[t])["P"][hi].astype(np.float32) - R[t][("small (14)", 0)].numpy()).max()) for t in et])
    def e2e(key, tag):
        P = P0.copy()
        if key: P[hi] = (sum(R[t][key] for t in et) / len(et)).numpy()
        best = None
        for sh in (1.5, 2.0, 2.5):
            v, i = topk(P, sh); p, mp, cf = soft(v, i); s, e = score(p, mp, f"{'+'.join(et)} {tag} sharp {sh} top-1 {(P[hi].argmax(1) == hid).mean():.4f}")
            if best is None or s > best[0]: best = (s, e)
        return best
    s0, e0 = e2e(None, "probs files as they are")
    for key in (("small (14)", 0), ("near16", 0), ("near16", 3), ("near24", 3), ("near32", 3), ("all (64)", 0), ("all (64)", 3)):
        s, e = e2e(key, str(key)); print("  gain over files (best sharp each) %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
