# compare inverse-rendering estimates (fable10_inv.py) of real images and renders: marginals, by noise tercile, and correlations
# usage: fable10_invcmp.py REAL.npz RENDER.npz
import sys, numpy as np
A, B = np.load(sys.argv[1]), np.load(sys.argv[2]); cols = list(A["cols"]); R, S = A["R"], B["R"]; ci = cols.index
def feats(R):
    f = dict(ncc=R[:, ci("ncc")], rot=np.abs(R[:, ci("rot")]), size=np.sqrt(R[:, ci("sx")] * R[:, ci("sy")]), aspect=np.abs(np.log(R[:, ci("sx")] / R[:, ci("sy")])), shift=np.maximum(np.abs(R[:, ci("tx")]), np.abs(R[:, ci("ty")])),
             blur=R[:, ci("blur")], bg=R[:, ci("bg")], contrast=R[:, ci("contrast")], grad=np.hypot(R[:, ci("gx")], R[:, ci("gy")]), noise=R[:, ci("noise")], cnr=R[:, ci("contrast")] / R[:, ci("noise")],
             specks=R[:, ci("specks")], dark=R[:, ci("dark")], occ=(R[:, ci("occ_n")] >= 6).astype(float), occ_n=R[:, ci("occ_n")], occ_side=np.maximum(R[:, ci("occ_h")], R[:, ci("occ_w")]), area=R[:, ci("inside")]); return f
fr_, fs = feats(R), feats(S); q = lambda v: " ".join("%7.2f" % t for t in np.quantile(v, [.01, .05, .25, .5, .75, .95, .99]))
print("quantiles 1/5/25/50/75/95/99, real then render")
for k in fr_: print("%-9s real %s\n          rend %s" % (k, q(fr_[k]), q(fs[k])))
for nm, f in (("real", fr_), ("render", fs)):
    t = np.quantile(f["cnr"], [1 / 3, 2 / 3]); g = np.searchsorted(t, f["cnr"]); print(nm, "by contrast/noise tercile (hardest first): medians")
    for k in ("ncc", "noise", "contrast", "blur", "size", "aspect", "rot", "shift", "occ", "specks", "bg", "grad", "area"): print("   %-9s" % k, " ".join("%7.3f" % (np.median(f[k][g == j]) if k != "occ" else f[k][g == j].mean()) for j in range(3)))
    ks = ("noise", "contrast", "blur", "size", "bg", "specks", "occ", "grad", "rot", "shift"); C = np.corrcoef(np.stack([f[k] for k in ks])); print(nm, "correlations:", ks)
    for i, k in enumerate(ks): print("   %-9s" % k, " ".join("%5.2f" % C[i, j] for j in range(len(ks))))
m = fr_["occ_n"] >= 6; m2 = fs["occ_n"] >= 6; print("occluded images: real %.3f render %.3f; occluder pixels real %s | render %s; longest side real %s | render %s" % (m.mean(), m2.mean(), q(fr_["occ_n"][m]), q(fs["occ_n"][m2]), q(fr_["occ_side"][m]), q(fs["occ_side"][m2])))
