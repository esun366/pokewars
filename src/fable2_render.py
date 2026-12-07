# does render_silhouettes() match the real images where it matters for noisy images? compare simple per-image
# statistics of 6,000 renders with 6,000 real images
import sys, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import sprites; sprites.dev = "cpu"
torch.manual_seed(0); mk, dex0 = sprites.load_masks("masks.npz"); x, _ = sprites.render_silhouettes(mk, 6000); syn = (x[:, 0] * 255).round().numpy().astype(np.float32)
c = np.load("cache.npz"); real = c["imgs"][np.random.RandomState(0).choice(len(c["imgs"]), 6000, replace=False)].astype(np.float32)
def stats(im):
    med = np.stack([ndimage.median_filter(v, 3) for v in im]); f = med.reshape(len(im), -1); noise = np.abs(im - med).reshape(len(im), -1).mean(1)
    bg, fg = np.quantile(f, .9, axis=1), np.quantile(f, .03, axis=1); con = bg - np.quantile(f, .1, axis=1)
    g = np.stack([ndimage.gaussian_filter(v, 1.5) for v in im]); thr = (bg + fg)[:, None, None] / 2; area = (g < thr).reshape(len(im), -1).mean(1)
    edge = np.abs(np.diff(g, axis=2)).reshape(len(im), -1).max(1) / np.maximum(bg - fg, 1)  # sharpness of the silhouette edge
    return dict(background=bg, silhouette=fg, contrast=con, noise=noise, snr=con / (noise + 1), frac0=(im == 0).reshape(len(im), -1).mean(1) * 1024, frac255=(im == 255).reshape(len(im), -1).mean(1) * 1024, area=area, edge=edge)
a, b = stats(real), stats(syn); q = [.01, .1, .25, .5, .75, .9, .99]
print("quantiles 1/10/25/50/75/90/99, real then render")
for k in a: print("%-11s real %s\n            rend %s" % (k, np.round(np.quantile(a[k], q), 2), np.round(np.quantile(b[k], q), 2)))
lo = np.quantile(a["snr"], .1); print("share of images below the real 10th percentile of contrast/noise: real 0.100, render %.3f; below the real 30th: render %.3f" % ((b["snr"] < lo).mean(), (b["snr"] < np.quantile(a["snr"], .3)).mean()))
