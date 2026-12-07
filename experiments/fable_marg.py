# per-image labels from the pair posterior (first-smaller rule + train-pair exclusion) against image-only labels
import sys, numpy as np, torch
sys.path.insert(0, "src")
import predict; predict.dev = "cpu"
from predict import pair_posterior
S = sys.argv[1]; c = np.load("cache.npz"); lab = c["id1"] >= 0
vr = np.where(np.isin(np.where(lab)[0], np.load("split.npz")["test_rows"]))[0]
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb = c["id1"][lab][vr], c["id2"][lab][vr]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; pos = np.full(len(c["imgs"]), -1); pos[hold] = np.arange(len(hold)); i1, i2 = pos[L1], pos[L2]
P = (H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3; P = P ** 2; P /= P.sum(1, keepdims=True)
seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[c["id1"][lab], c["id2"][lab]] = True; ps = np.load("pseudo_pairs_split.npz"); seen[ps["a"], ps["b"]] = True; seen[ya, yb] = False
v, i = torch.tensor(P[:, 1:]).topk(20, 1); i = i + 1; w, A, B = pair_posterior(v[i1], i[i1], v[i2], i[i2], seen)
m1, m2 = w.sum(2), w.sum(1)  # marginals over the top-20 of each side
for nm, conf, pick, t in [("image only, side 1", v[i1][:, 0], i[i1][:, 0], ya), ("pair posterior, side 1", m1.max(1).values, i[i1].gather(1, m1.argmax(1)[:, None])[:, 0], ya),
                          ("image only, side 2", v[i2][:, 0], i[i2][:, 0], yb), ("pair posterior, side 2", m2.max(1).values, i[i2].gather(1, m2.argmax(1)[:, None])[:, 0], yb)]:
    ok = pick.numpy() == t; cf = conf.numpy()
    print("%-24s top-1 %.4f | conf >= 0.9: coverage %.4f precision %.4f | conf >= 0.5: coverage %.4f precision %.4f" % (nm, ok.mean(), (cf >= .9).mean(), ok[cf >= .9].mean(), (cf >= .5).mean(), ok[cf >= .5].mean()))
