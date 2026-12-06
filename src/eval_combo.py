# local test of a weighted mix of classifier probs, sharpened by a power, against a matchup table
# usage: eval_combo.py T_val.npy probsA.npz:wA [probsB.npz:wB ...]
import sys, numpy as np, torch
sys.path.insert(0, "src")
from predict import topk, pair_posterior, expected_score, dev
c = np.load("cache.npz"); lab = c["id1"] >= 0
T = torch.tensor(np.load(sys.argv[1]), device=dev)
vr = np.load(sys.argv[1].replace(".npy", "_valrows.npy"))
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
need = np.unique(np.concatenate([L1, L2])); pos = {v: k for k, v in enumerate(need)}
P = None
for arg in sys.argv[2:]:
    f, w = arg.rsplit(":", 1)
    p = np.load(f)["P"][need].astype(np.float32) * float(w)
    P = p if P is None else P + p
seen = torch.zeros(1026, 1026, dtype=torch.bool, device=dev); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ya, yb] = False
i1, i2 = np.array([pos[x] for x in L1]), np.array([pos[x] for x in L2])
print("image top1 acc", ((P[i1].argmax(1) == ya).mean() + (P[i2].argmax(1) == yb).mean()) / 2)
for sharp in (1, 2, 3, 4, 6):
    Q = P ** sharp; Q /= Q.sum(1, keepdims=True)
    v, i = topk(Q)
    w, A, B = pair_posterior(v[i1], i[i1], v[i2], i[i2], seen)
    pred = expected_score(w, A, B, T).clamp(0, 10).cpu().numpy()
    r = np.sqrt(((pred - yy) ** 2).mean())
    print(f"sharpen {sharp}: rmse {r:.4f} score {100 * (1 - r / 4.382900214041612):.2f}", flush=True)
