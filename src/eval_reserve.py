# local test with cross-row pair reservation: pairs claimed confidently by test rows, unlabeled training rows
# or other validation rows are forbidden to each validation row
# usage: SHARP=2 eval_reserve.py T_val.npy pseudo_pairs.npz probsA.npz:w,probsB.npz:w,...
import os, sys, numpy as np, torch
sys.path.insert(0, "src")
sys.argv = [sys.argv[0], "evaluate", sys.argv[3], sys.argv[1], sys.argv[2]]
import pipeline as pl  # loads probs (with SHARP) and the table, defines run/reserve/seen_mask; its evaluate branch prints the baseline
c, lab, y = pl.c, pl.lab, pl.y
vr = np.load(sys.argv[3].replace(".npy", "_valrows.npy"))
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb, yy = pl.id1[lab][vr], pl.id2[lab][vr], y[lab][vr]
ps = np.load(sys.argv[4])
base = pl.seen_mask((ps["a"], ps["b"])); base[ya, yb] = False
pool1 = np.concatenate([L1, c["te1"]]); pool2 = np.concatenate([L2, c["te2"]])
for thr in (0.9, 0.97):
    seen, own = pl.reserve(pl.P, pool1, pool2, pl.T, base, thr)
    pred, mp, _ = pl.run(pl.P, L1, L2, pl.T, seen, own=own[:len(vr)])
    r = np.sqrt(((np.clip(pred, 0, 10) - yy) ** 2).mean())
    print(f"reserve thr {thr}: rmse {r:.4f} score {100 * (1 - r / 4.382900214041612):.2f}  pair acc {((mp[:, 0] == ya) & (mp[:, 1] == yb)).mean():.4f}", flush=True)
