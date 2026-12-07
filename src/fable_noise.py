# per-image noise model facts: background and silhouette levels, gaussian sigma, salt-and-pepper rate
import numpy as np
from scipy import ndimage
c = np.load("cache.npz"); rs = np.random.RandomState(0); idx = rs.choice(len(c["imgs"]), 4000, replace=False); x = c["imgs"][idx].astype(np.float32)
med = np.stack([ndimage.median_filter(v, 5) for v in x]); res = x - np.stack([ndimage.median_filter(v, 3) for v in x])
bg = np.quantile(med.reshape(len(x), -1), .9, axis=1); fg = np.quantile(med.reshape(len(x), -1), .03, axis=1)
sig = 1.4826 * np.median(np.abs(res.reshape(len(x), -1)), axis=1) / 0.8  # rough: 3x3 median residual underestimates sigma
z0 = (x == 0).reshape(len(x), -1).mean(1); z255 = (x == 255).reshape(len(x), -1).mean(1)
q = lambda v: np.round(np.quantile(v, [.01, .1, .25, .5, .75, .9, .99]), 3)
print("quantiles 1/10/25/50/75/90/99")
print("background level", q(bg)); print("silhouette level", q(fg)); print("contrast bg-fg", q(bg - fg)); print("noise sigma (rough)", q(sig))
print("contrast/sigma", q((bg - fg) / sig)); print("frac pixels == 0", q(z0)); print("frac pixels == 255", q(z255))
print("corr(sigma, contrast) %.3f corr(sigma, frac0) %.3f corr(frac0, frac255) %.3f" % (np.corrcoef(sig, bg - fg)[0, 1], np.corrcoef(sig, z0)[0, 1], np.corrcoef(z0, z255)[0, 1]))
print("distinct values of round(frac0*1024):", np.unique(np.round(z0 * 1024)).astype(int)[:40])
