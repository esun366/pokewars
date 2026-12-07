import sys, numpy as np
sc = np.load(sys.argv[1] + "/source_scores.npy"); V = ("art", "v_home", "sprites", "v_back", "v_showdown", "v_showdown_back", "v_bw", "v_xy", "v_plat", "v_em")
a, h, s = sc[:, 0], sc[:, 1], sc[:, 2]
for m in (0.0, 0.02, 0.05):
    print("margin %.2f: art clearly best %.3f | home clearly best %.3f | sprites clearly best %.3f | none clear %.3f" % (m, (a > np.maximum(h, s) + m).mean(), (h > np.maximum(a, s) + m).mean(), (s > np.maximum(a, h) + m).mean(), 1 - ((a > np.maximum(h, s) + m) | (h > np.maximum(a, s) + m) | (s > np.maximum(a, h) + m)).mean()))
for nm, w in [("art wins", (a > h) & (a > s)), ("home wins", (h > a) & (h > s)), ("sprites wins", (s > a) & (s > h))]:
    print("%-13s n=%d: winner ncc median %.3f, quartiles %s; runner-up median %.3f" % (nm, w.sum(), np.median(np.max(sc[w, :3], 1)), np.round(np.quantile(np.max(sc[w, :3], 1), [.25, .75]), 3), np.median(np.sort(sc[w, :3], 1)[:, 1])))
b3 = np.max(sc[:, :3], 1); print("best-of-3 ncc histogram (0.5..1 by 0.05):", np.histogram(b3, bins=np.arange(0.5, 1.01, 0.05))[0])
print("median ncc per source over all images:", {V[v]: round(float(np.nanmedian(sc[:, v])), 3) for v in range(10)})
print("corr(art ncc, home ncc) %.3f" % np.corrcoef(a, h)[0, 1])
