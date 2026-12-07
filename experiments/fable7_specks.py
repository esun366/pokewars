# speck model of the real images: dark specks on the background and bright specks on the silhouette (rate per image, values)
import numpy as np
from scipy import ndimage
rs = np.random.RandomState(0); c = np.load("cache.npz"); im = c["imgs"][rs.choice(len(c["imgs"]), 8000, replace=False)].astype(np.float32)
pr, sr, pv, sv, sdv, pr_all = [], [], [], [], [], []
for x in im:
    med = ndimage.median_filter(x, 5); bgm = ndimage.binary_erosion(med > np.quantile(med, .55), iterations=2); fgm = ndimage.binary_erosion(med < np.quantile(med, .15), iterations=1)
    if bgm.sum() < 80 or fgm.sum() < 30: continue
    r = x - med; sd = 1.4826 * np.median(np.abs(r[bgm] - np.median(r[bgm]))) + 1e-6; bgl, fgl = np.median(x[bgm]), np.median(x[fgm])
    p = bgm & (x < (bgl + fgl) / 2 - 1.0 * sd) & (r < -4 * sd); s = fgm & (x > (bgl + fgl) / 2 + 1.0 * sd) & (r > 4 * sd)
    pr.append(p.sum() / bgm.sum()); sr.append(s.sum() / fgm.sum()); pv += list((x[p] - fgl) / (bgl - fgl)); sv += list((x[s] - fgl) / (bgl - fgl)); sdv.append(sd); pv_raw = x[p]; pr_all += list(pv_raw)
pr, sr, sdv = np.array(pr), np.array(sr), np.array(sdv); q = [.05, .25, .5, .75, .95]
print("images", len(pr)); print("dark specks on background: share of pixels per image, quantiles 5/25/50/75/95: %s, mean %.4f, images with none %.3f" % (np.round(np.quantile(pr, q), 4), pr.mean(), (pr == 0).mean()))
print("   gray value of the specks: %s; position between silhouette level (0) and background level (1): %s" % (np.round(np.quantile(pr_all, q), 0), np.round(np.quantile(pv, q), 2)))
print("bright specks on silhouette: share per image %s, mean %.4f, none %.3f; position (0 = silhouette level, 1 = background level): %s" % (np.round(np.quantile(sr, q), 4), sr.mean(), (sr == 0).mean(), np.round(np.quantile(sv, q), 2)))
print("corr(dark speck rate, bright speck rate) per image %.3f; corr(dark speck rate, noise sd) %.3f" % (np.corrcoef(pr, sr)[0, 1], np.corrcoef(pr, sdv)[0, 1]))
t = np.quantile(sdv, [0, 1 / 3, 2 / 3, 1]); print("dark speck rate by noise tercile:", [round(float(pr[(sdv >= lo) & (sdv <= hi)].mean()), 4) for lo, hi in zip(t[:-1], t[1:])], "bright:", [round(float(sr[(sdv >= lo) & (sdv <= hi)].mean()), 4) for lo, hi in zip(t[:-1], t[1:])])
