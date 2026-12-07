# shift check with the one model that never trained on test pseudo labels
import numpy as np
c = np.load("cache.npz"); z = np.load("probs_s0_split.npz"); P = z["P"]; hold = z["hold_img"]; rs = np.random.RandomState(0)
te = rs.choice(np.concatenate([c["te1"], c["te2"]]), 20000, replace=False); te.sort()
u = c["id1"] < 0; un = rs.choice(np.unique(np.concatenate([c["tr1"][u], c["tr2"][u]])), 20000, replace=False); un.sort()
q = [.05, .1, .25, .5, .75]
for nm, ix in [("held-out labeled", hold), ("test", te), ("unlabeled train", un)]:
    m = P[ix].astype(np.float32).max(1); print("%-18s max prob quantiles 5/10/25/50/75 %s share under 0.5: %.4f" % (nm, np.round(np.quantile(m, q), 3), (m < .5).mean()))
