# occlusion in the real images: light holes fully inside the silhouette (rate, size, squareness), measured the same
# way on real images, on renders without occlusion (natural holes) and on renders with candidate occlusion settings
import sys, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import fable7_render as fr
torch.manual_seed(0); rs = np.random.RandomState(0); c = np.load("cache.npz"); imgs = c["imgs"]
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
def holes(im):
    out = []
    for x in im:
        g = ndimage.gaussian_filter(x, 0.8); bg, fg = np.quantile(g, .9), np.quantile(g, .03); m = g < (bg + fg) / 2; m = ndimage.binary_opening(m); hl = ndimage.binary_fill_holes(m) & ~m; lb, k = ndimage.label(hl)
        if k == 0: out.append((0, 0, 0, 0, m.mean())); continue
        sz = ndimage.sum(hl, lb, range(1, k + 1)); b = int(np.argmax(sz)) + 1; sl = ndimage.find_objects(lb)[b - 1]; h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start; out.append((sz.max(), h, w, sz.max() / (h * w), m.mean()))
    return np.array(out)
def rep(nm, H):
    big = H[:, 0] >= 12; B = H[big]; q = lambda v: np.round(np.quantile(v, [.1, .25, .5, .75, .9]), 1) if len(v) else "-"
    print("%-34s holes >= 12 px: %.3f of images | area %s | height %s width %s | fill of bounding box %s | square-ish (fill > 0.7 and |h-w| <= 2): %.3f | silhouette area %.3f" % (nm, big.mean(), q(B[:, 0]), q(B[:, 1]), q(B[:, 2]), q(B[:, 3]), ((B[:, 3] > 0.7) & (np.abs(B[:, 1] - B[:, 2]) <= 2)).mean() if len(B) else 0, H[:, 4].mean()), flush=True)
ix = rs.choice(len(imgs), 12000, replace=False); x = imgs[ix].astype(np.float32); s = snr(x); thr = np.median(s); rep("REAL (cleaner half)", holes(x[s >= thr]))
mz = np.load("masks.npz"); mk = torch.tensor(mz["mask"][mz["source"] < 2]).float()[:, None] / 255
def rend(cfg, n=12000):
    xs, _ = fr.render(mk, n, cfg); xr = (xs[:, 0] * 255).round().numpy().astype(np.float32); return xr[snr(xr) >= thr]
import ast
for spec in sys.argv[1:]:
    kw = ast.literal_eval(spec); rep("render " + spec, holes(rend(dict(fr.CFG, **kw))))
