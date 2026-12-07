# is the generator's augmentation strength coupled across knobs? inverse-rendering estimates by decile of estimated noise
# usage: fable10_sev.py INV.npz [INV2.npz ...]
import sys, numpy as np
for f in sys.argv[1:]:
    A = np.load(f); R = A["R"]; c = list(A["cols"]); g = lambda k: R[:, c.index(k)]; nz = g("noise"); d = np.searchsorted(np.quantile(nz, np.linspace(0, 1, 11))[1:-1], nz)
    F = dict(noise=nz, ncc=g("ncc"), absrot=np.abs(g("rot")), blur=g("blur"), size=np.sqrt(g("sx") * g("sy")), absasp=np.abs(np.log(g("sx") / g("sy"))), shift=np.maximum(np.abs(g("tx")), np.abs(g("ty"))), contrast=g("contrast"), bg=g("bg"),
             grad=np.hypot(g("gx"), g("gy")), specks=g("specks"), dark=g("dark"), occ=(g("occ_n") >= 6) * 1.0, area=g("inside"))
    print(f, "n", len(R), "| rows: noise decile (cleanest first); columns: quantiles 10 / 50 / 90 (mean for occ)")
    print("     " + "".join("%-22s" % k for k in F))
    for j in range(10):
        m = d == j; print("  %d  " % j + "".join(("%-22s" % ("%.3f" % F[k][m].mean())) if k == "occ" else "%-22s" % ("%.2f %.2f %.2f" % tuple(np.quantile(F[k][m], [.1, .5, .9]))) for k in F))
