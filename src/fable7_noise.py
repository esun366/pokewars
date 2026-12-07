# what is the real noise? background-region residual statistics of real images against renders, by noise level:
# spread, tails (dark and bright outliers), neighbour correlation, and how outliers sit relative to the image levels
# usage: fable7_noise.py ['{cfg overrides}' ...]
import sys, ast, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import fable7_render as fr
torch.manual_seed(0); rs = np.random.RandomState(0); c = np.load("cache.npz")
def analyse(im):
    out = []
    for x in im:
        med = ndimage.median_filter(x, 5); bgm = ndimage.binary_erosion(med > np.quantile(med, .55), iterations=2); fgm = ndimage.binary_erosion(med < np.quantile(med, .12), iterations=1)
        if bgm.sum() < 60: continue
        r = x - med; rb = r[bgm]; sd = 1.4826 * np.median(np.abs(rb - np.median(rb))) + 1e-6; z = rb / sd
        h = (r[:, 1:] * r[:, :-1])[bgm[:, 1:] & bgm[:, :-1]].mean() / (rb.var() + 1e-9); v = (r[1:] * r[:-1])[bgm[1:] & bgm[:-1]].mean() / (rb.var() + 1e-9)
        bgl, fgl = np.median(x[bgm]), (np.median(x[fgm]) if fgm.sum() > 5 else np.nan); dark = x[bgm][z < -4.5]; rf = r[fgm] / sd if fgm.sum() > 5 else np.array([0.0])
        out.append((sd, rb.std() / sd, (z < -4.5).mean(), (z > 4.5).mean(), h, v, bgl, fgl, np.median(dark) if len(dark) else np.nan, (x[bgm] >= 250).mean(), (rf > 4.5).mean(), (rf < -4.5).mean(), ((np.abs(z) > 2.5) & (np.abs(z) < 4.5)).mean()))
    return np.array(out)
def rep(nm, A):
    qs = np.quantile(A[:, 0], [0, 1 / 3, 2 / 3, 1]); print(nm)
    for lo, hi, tag in zip(qs[:-1], qs[1:], ("low noise", "mid noise", "high noise")):
        B = A[(A[:, 0] >= lo) & (A[:, 0] <= hi)]
        print("   %-10s robust sd %5.1f | sd/robust sd %.2f | background: dark outliers %.4f, bright %.4f, 2.5-4.5 sd %.4f (gaussian 0.0124) | neighbour corr h %+.3f v %+.3f | background level %.0f, silhouette %.0f, dark outlier value %.0f | bg pixels >= 250: %.4f | silhouette: bright outliers %.4f, dark %.4f" % (tag, B[:, 0].mean(), B[:, 1].mean(), B[:, 2].mean(), B[:, 3].mean(), B[:, 12].mean(), B[:, 4].mean(), B[:, 5].mean(), B[:, 6].mean(), np.nanmean(B[:, 7]), np.nanmean(B[:, 8]), B[:, 9].mean(), B[:, 10].mean(), B[:, 11].mean()))
rep("REAL", analyse(c["imgs"][rs.choice(len(c["imgs"]), 5000, replace=False)].astype(np.float32)))
mz = np.load("masks.npz"); mk = torch.tensor(mz["mask"][mz["source"] < 2]).float()[:, None] / 255
for spec in sys.argv[1:] or ["{}"]:
    xs, _ = fr.render(mk, 5000, dict(fr.OLD if "OLD" in spec else fr.CFG, **ast.literal_eval(spec.replace("OLD", "")))); rep("RENDER " + spec, analyse((xs[:, 0] * 255).round().numpy().astype(np.float32)))
