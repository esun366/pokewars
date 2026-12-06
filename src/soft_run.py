# soft pair reservation (src/fable5_soft.py) on a probs ensemble
# usage: SHARP=2 soft_run.py eval T_split.npy probsA.npz:w,...            (local test on the split's val rows)
#        SHARP=2 soft_run.py submit T_full.npy probsA.npz:w,... out.csv    (kaggle submission)
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
from fable5_soft import soft_reserve
mode, tpath, spec = sys.argv[1:4]
P = 0
for part in spec.split(","):
    f, w = part.rsplit(":", 1); P = P + np.load(f)["P"].astype(np.float32) * float(w)
P = P ** float(os.environ.get("SHARP", 2)); P /= P.sum(1, keepdims=True)
c = np.load("cache.npz"); lab = c["id1"] >= 0; u = ~lab
T = torch.tensor(np.load(tpath), device="cuda").float()
seen = torch.zeros(1026, 1026, dtype=torch.bool, device="cuda"); seen[c["id1"][lab], c["id2"][lab]] = True
r1, r2 = [c["te1"], c["tr1"][u]], [c["te2"], c["tr2"][u]]
yobs = [np.full(len(c["te1"]), np.nan, np.float32), c["y"][u].astype(np.float32)]
if mode == "eval":
    vr = np.load(tpath.replace(".npy", "_valrows.npy")); ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
    seen[ya, yb] = False
    r1.insert(0, c["tr1"][lab][vr]); r2.insert(0, c["tr2"][lab][vr]); yobs.insert(0, np.full(len(vr), np.nan, np.float32))
res = soft_reserve(P, np.concatenate(r1), np.concatenate(r2), T, seen, np.concatenate(yobs), k=int(os.environ.get("K", 20)), marginals=mode == "labels")
pred, mp, cf = res[:3]
if mode == "eval":
    n = len(vr); r = np.sqrt(((np.clip(pred[:n], 0, 10) - yy) ** 2).mean())
    print(f"soft reserve: rmse {r:.4f} score {100 * (1 - r / 4.382900214041612):.2f}  pair acc {((mp[:n, 0] == ya) & (mp[:n, 1] == yb)).mean():.4f}", flush=True)
elif mode == "labels":
    # round-6 style pseudo labels: each test / unlabeled-train image's best id from its row's soft pair posterior
    thr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.95
    img = np.concatenate([np.concatenate(r1), np.concatenate(r2)]); (p1, i1), (p2, i2) = res[3], res[4]
    pr, ids = np.concatenate([p1, p2]), np.concatenate([i1, i2])
    o = np.argsort(-pr); img, pr, ids = img[o], pr[o], ids[o]; _, first = np.unique(img, return_index=True)  # most confident row per image
    img, pr, ids = img[first], pr[first], ids[first]; k = pr >= thr
    np.savez(sys.argv[4], img=img[k], id=ids[k]); print("labels kept", k.sum(), "of", len(img), "images at", thr)
else:
    sub = pd.read_csv("data/sample_submission.csv"); sub["result"] = np.clip(pred[:len(c["te1"])], 0, 10)
    assert len(sub) == 80000; sub.to_csv(sys.argv[4], index=False); print("wrote", sys.argv[4], "mean conf", cf[:80000].mean().round(4))
