# background shading in real images against renders: fit a plane (and a radial term) to background pixels
import sys, ast, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import fable9_render as fr
torch.manual_seed(0); rs = np.random.RandomState(0); c = np.load("cache.npz"); yy, xx = np.mgrid[0:32, 0:32] / 31.0 - 0.5; rr = xx ** 2 + yy ** 2
def fit(im):
    out = []
    for x in im:
        med = ndimage.median_filter(x, 5); m = ndimage.binary_erosion(med > np.quantile(med, .5), iterations=2) & (x > 30) & (x < 240)
        if m.sum() < 120: continue
        A = np.stack([np.ones(m.sum()), xx[m], yy[m], rr[m]], 1); co = np.linalg.lstsq(A, x[m], rcond=None)[0]; res = x[m] - A @ co
        fgm = ndimage.binary_erosion(med < np.quantile(med, .15), iterations=1) & (x > 30) & (x < 240); fs = np.nan
        if fgm.sum() > 40:
            B = np.stack([np.ones(fgm.sum()), xx[fgm], yy[fgm]], 1); cf = np.linalg.lstsq(B, x[fgm], rcond=None)[0]; fs = np.hypot(cf[1], cf[2]) * np.sign(cf[1] * co[1] + cf[2] * co[2])
        out.append((co[1], co[2], co[3], np.hypot(co[1], co[2]), res.std(), fs))
    return np.array(out)
def rep(nm, A):
    q = lambda v: np.round(np.nanquantile(v, [.05, .25, .5, .75, .95]), 1)
    print("%-22s slope x %s | slope y %s | slope size (gray levels across the frame) %s | radial term %s | silhouette slope along the background's direction %s" % (nm, q(A[:, 0]), q(A[:, 1]), q(A[:, 3]), q(A[:, 2]), q(A[:, 5])), flush=True)
rep("REAL", fit(c["imgs"][rs.choice(len(c["imgs"]), 5000, replace=False)].astype(np.float32)))
mz = np.load("masks2.npz"); mk = torch.tensor(mz["mask"]).float()[:, None] / 255
for spec in sys.argv[1:] or ["{}"]:
    xs, _ = fr.render(mk, 5000, dict(fr.CFG, **ast.literal_eval(spec))); rep("RENDER " + spec, fit((xs[:, 0] * 255).round().numpy().astype(np.float32)))
