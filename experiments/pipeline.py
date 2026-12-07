# end-to-end steps that use classifier probs and a matchup table
# pseudo PROBS T OUT.npz      label unlabeled train rows -> pseudo pairs for matchup.py --pseudo
# evaluate PROBS T_val       rmse on validation rows, ids guessed from images (matchup.py --val --holdfrom)
# submit PROBS T OUT.csv [PSEUDO]   write the kaggle file
# PROBS may be a comma list of npz:weight; SHARP=2 sharpens the averaged probs
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
from predict import topk, pair_posterior, expected_score, dev

c = np.load("cache.npz"); id1, id2, y = c["id1"], c["id2"], c["y"]
lab = id1 >= 0

def seen_mask(extra=None):
    s = torch.zeros(1026, 1026, dtype=torch.bool, device=dev); s[id1[lab], id2[lab]] = True
    if extra is not None: s[extra[0], extra[1]] = True
    return s

def run(P, r1, r2, T, seen, bs=4096, yobs=None, sigma=1.0, own=None):
    # yobs: observed scores; when given, each candidate pair is also weighted by how well T fits it
    v, i = topk(P)
    outs, maps, confs = [], [], []
    for st in range(0, len(r1), bs):
        a, b = r1[st:st + bs], r2[st:st + bs]
        w, A, B = pair_posterior(v[a], i[a], v[b], i[b], seen, own=None if own is None else torch.tensor(own[st:st + bs]))
        if yobs is not None:
            yo = torch.tensor(yobs[st:st + bs], device=dev)[:, None, None]
            w = w * torch.exp(-(T[A, B] - yo) ** 2 / (2 * sigma ** 2))
            w = w / w.sum((1, 2), keepdim=True).clamp(min=1e-30)
        outs.append(expected_score(w, A, B, T).cpu())
        flat = w.flatten(1); m = flat.argmax(1)
        maps.append(torch.stack([A.flatten(1).gather(1, m[:, None])[:, 0], B.flatten(1).gather(1, m[:, None])[:, 0]], 1).cpu())
        confs.append(flat.max(1).values.cpu())
    return torch.cat(outs).numpy(), torch.cat(maps).numpy(), torch.cat(confs).numpy()

def load_probs(spec, sharp):
    # spec: one npz, or a comma list of npz:weight to average; sharp raises probs to a power (2 was best locally)
    P = 0
    for part in spec.split(","):
        f, w = (part.rsplit(":", 1) + ["1"])[:2] if ":" in part else (part, "1")
        P = P + np.load(f)["P"].astype(np.float32) * float(w)
    P = P ** sharp
    return P / P.sum(1, keepdims=True)

import os
def reserve(P, rows1, rows2, T, seen, thr):
    # every pair occurs once across train and test: a row's confident pair is forbidden to all other rows
    _, mp, conf = run(P, rows1, rows2, T, seen)
    own = np.where((conf >= thr)[:, None], mp, -1)
    s = seen.clone(); k = conf >= thr; s[mp[k, 0], mp[k, 1]] = True
    return s, own

cmd, probs = sys.argv[1], sys.argv[2]
P = load_probs(probs, float(os.environ.get("SHARP", 1)))
probs = probs.split(",")[0].rsplit(":", 1)[0]  # evaluate reads hold_img from the first file
T = torch.tensor(np.load(sys.argv[3]), device=dev)

if cmd == "pseudo":
    u = ~lab
    pred, mp, conf = run(P, c["tr1"][u], c["tr2"][u], T, seen_mask(), yobs=y[u])
    print("unlabeled rows", u.sum(), "conf>0.9", (conf > 0.9).mean().round(4), "conf>0.5", (conf > 0.5).mean().round(4))
    # a pair can occur once in the data, so drop any pair claimed by two rows
    key = mp[:, 0] * 1026 + mp[:, 1]; _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    keep = (conf > 0.5) & (cnt[inv] == 1)
    print("kept", keep.sum(), "dropped as duplicate pairs", ((conf > 0.5) & (cnt[inv] > 1)).sum())
    np.savez(sys.argv[4], rows=np.where(u)[0][keep], a=mp[keep, 0], b=mp[keep, 1], y=y[u][keep], w=conf[keep].astype(np.float32))
elif cmd == "evaluate":
    # val rows of the table fit, as indices into the labeled rows
    vr = np.load(sys.argv[3].replace(".npy", "_valrows.npy"))
    L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya = id1[lab][vr]; yb = id2[lab][vr]; yy = y[lab][vr]
    # the val pairs themselves were excluded from the table fit, so drop them from the seen mask too
    s = seen_mask(); s[ya, yb] = False
    pred, mp, conf = run(P, L1, L2, T, s)
    oracle = T[ya, yb].cpu().numpy()
    hold = np.load(probs)["hold_img"]; both = np.isin(L1, hold) & np.isin(L2, hold)
    r = lambda p, m=slice(None): np.sqrt(((np.clip(p, 0, 10)[m] - yy[m]) ** 2).mean())
    print(f"val rows {len(vr)}  true-id rmse {r(oracle):.4f}  image rmse {r(pred):.4f} (score {100*(1-r(pred)/4.382900214041612):.2f})")
    print(f"rows with both images unseen by classifier: {both.sum()}  image rmse {r(pred, both):.4f}  pair id acc {((mp[:,0]==ya)&(mp[:,1]==yb))[both].mean():.4f}")
elif cmd == "submit":
    extra = None
    if len(sys.argv) > 5:
        ps = np.load(sys.argv[5]); extra = (ps["a"], ps["b"])
    seen = seen_mask(extra); own = None
    if os.environ.get("RESERVE"):  # forbid each test row the pairs other test rows confidently claim
        seen, own = reserve(P, c["te1"], c["te2"], T, seen, float(os.environ["RESERVE"]))
    pred, _, conf = run(P, c["te1"], c["te2"], T, seen, own=own)
    sub = pd.read_csv("data/sample_submission.csv"); sub["result"] = np.clip(pred, 0, 10)
    assert len(sub) == 80000 and sub.result.between(0, 10).all()
    sub.to_csv(sys.argv[4], index=False)
    print("wrote", sys.argv[4], "mean conf", conf.mean().round(4), "pred mean", sub.result.mean().round(3))
