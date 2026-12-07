# where the remaining val-row error sits, for a saved ensemble: truth pair in the candidates, its weight before and after reservation,
# and the squared error by case. usage: fableB_diag.py SCRATCH [ens.npy]
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]; E = np.load(sys.argv[2] if len(sys.argv) > 2 else S + "/ens7_near16_hold.npy"); v, i = topk(E)
tk = torch.tensor(ya * 1026 + yb).long()
def tw(rounds):
    p, mp, cf, w, key, TA = soft(v, i, rounds=rounds, full=True); m = key[:n] == tk[:, None, None]
    return p[:n], mp[:n], cf[:n], (w[:n] * m).sum((1, 2)).numpy(), m.flatten(1).any(1).numpy()
p0, mp0, cf0, t0, inc = tw(0); p3, mp3, cf3, t3, _ = tw(3)
e = (np.clip(p3, 0, 10) - yy) ** 2; ok = (mp3[:, 0] == ya) & (mp3[:, 1] == yb); tot = e.sum()
a_ok = E[c["tr1"][lab][vr]].argmax(1) == ya; b_ok = E[c["tr2"][lab][vr]].argmax(1) == yb
print("rows %d, score %.2f, pair right %.4f" % (n, 100 * (1 - np.sqrt(e.mean()) / 4.382900214041612), ok.mean()))
def line(tag, m): print(f"{tag}: rows {m.sum()} ({100 * m.mean():.2f}%), share of squared error {100 * e[m].sum() / tot:.1f}%, rmse {np.sqrt(e[m].mean()):.3f}, mean truth weight {t3[m].mean():.3f}")
line("pair right", ok); line("pair wrong", ~ok); line("  truth pair not among the 20 x 20 candidates", ~ok & ~inc); line("  truth among candidates", ~ok & inc)
line("  both images top-1 right, pair still wrong", ~ok & a_ok & b_ok); line("  one image wrong", ~ok & (a_ok ^ b_ok)); line("  both images wrong", ~ok & ~a_ok & ~b_ok)
line("pair right though an image top-1 is wrong (rescued)", ok & ~(a_ok & b_ok)); line("images both right", a_ok & b_ok)
line("reservation lowered the truth weight by over half (wrong rows)", ~ok & (t3 < 0.5 * t0)); line("reservation lowered the truth weight by over half (all rows)", t3 < 0.5 * t0)
line("pair wrong before reservation", ~((mp0[:, 0] == ya) & (mp0[:, 1] == yb)))
print("truth weight quantiles on wrong rows (5, 25, 50, 75, 95%):", np.round(np.quantile(t3[~ok], [.05, .25, .5, .75, .95]), 4))
print("right rows by confidence: ", [(lo, int(((cf3 >= lo) & (cf3 < hi_) & ok).sum()), "rmse %.3f" % np.sqrt(e[(cf3 >= lo) & (cf3 < hi_) & ok].mean())) for lo, hi_ in ((0, .5), (.5, .8), (.8, .95), (.95, .99), (.99, 1.01))])
print("calibration: confidence bin, rows, share pair right:", [(lo, int(((cf3 >= lo) & (cf3 < hi_)).sum()), round(float(ok[(cf3 >= lo) & (cf3 < hi_)].mean()), 3)) for lo, hi_ in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .97), (.97, .995), (.995, 1.01))])
tt = T[torch.tensor(ya).long(), torch.tensor(yb).long()].numpy(); print("true-id rmse on these rows %.3f; share of squared error that is table error on right rows: %.1f%%" % (np.sqrt(((np.clip(tt, 0, 10) - yy) ** 2).mean()), 100 * ((np.clip(tt, 0, 10) - yy) ** 2)[ok].sum() / tot))
