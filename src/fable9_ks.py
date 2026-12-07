# which per-image statistic still differs between real images and renders? two-sample KS distance per statistic
# usage: fable9_ks.py '{cfg overrides}' ...
import sys, ast, numpy as np, torch
from scipy import ndimage
from scipy.stats import ks_2samp, kurtosis
sys.path.insert(0, "src")
import fable9_render as fr
torch.manual_seed(0); rs = np.random.RandomState(0); c = np.load("cache.npz"); yy, xx = np.mgrid[0:32, 0:32]
def stats(im):
    out = []
    for x in im:
        med = ndimage.median_filter(x, 5); bgm = ndimage.binary_erosion(med > np.quantile(med, .55), iterations=2); fgm = ndimage.binary_erosion(med < np.quantile(med, .15), iterations=1)
        if bgm.sum() < 80 or fgm.sum() < 30: continue
        ok = (x != 25) & (x != 245); r = x - med; rb, rf = r[bgm & ok], r[fgm & ok]; sdb = 1.4826 * np.median(np.abs(rb - np.median(rb))) + 1e-6; sdf = 1.4826 * np.median(np.abs(rf - np.median(rf))) + 1e-6
        bgl, fgl = np.median(x[bgm]), np.median(x[fgm]); g = ndimage.gaussian_filter(x, 1.0); m = g < (bgl + fgl) / 2; gm = np.hypot(*np.gradient(g)); edge = np.quantile(gm, .97) / max(bgl - fgl, 1)
        ys, xs_ = np.where(m); h = (ys.max() - ys.min() + 1) if len(ys) else 0; w = (xs_.max() - xs_.min() + 1) if len(ys) else 0; touch = int(m[0].any()) + int(m[-1].any()) + int(m[:, 0].any()) + int(m[:, -1].any())
        mid = (g > fgl + 0.25 * (bgl - fgl)) & (g < fgl + 0.75 * (bgl - fgl))
        out.append(dict(background=bgl, silhouette=fgl, contrast=bgl - fgl, noise_bg=sdb, noise_sil_over_bg=sdf / sdb, n25=(x == 25).sum(), n245=(x == 245).sum(), n255=(x == 255).sum(), n0=(x == 0).sum(), area=m.mean(), height=h, width=w,
                        edges_touched=touch, edge_sharpness=edge, halftone_share=mid.mean() / max(m.mean(), .02), kurt_bg=kurtosis(rb), cy=ys.mean() if len(ys) else 16, cx=xs_.mean() if len(ys) else 16, n25_in_sil=((x == 25) & fgm).sum() / fgm.sum(), n245_in_bg=((x == 245) & bgm).sum() / bgm.sum(), sil_spread=np.std(med[fgm]) / max(bgl - fgl, 1), bg_spread=np.std(med[bgm]) / max(bgl - fgl, 1)))
    return {k: np.array([o[k] for o in out]) for k in out[0]}
R = stats(c["imgs"][rs.choice(len(c["imgs"]), 5000, replace=False)].astype(np.float32)); mz = np.load("masks2.npz"); mk = torch.tensor(mz["mask"]).float()[:, None] / 255
for spec in sys.argv[1:] or ["{}"]:
    xs, _ = fr.render(mk, 5000, dict(fr.CFG, **ast.literal_eval(spec))); S_ = stats((xs[:, 0] * 255).round().numpy().astype(np.float32)); print("RENDER", spec)
    for k in sorted(R, key=lambda k: -ks_2samp(R[k], S_[k])[0]):
        q = lambda v: np.round(np.quantile(v, [.05, .25, .5, .75, .95]), 3); print("   %-18s KS %.3f | real %s | render %s" % (k, ks_2samp(R[k], S_[k])[0], q(R[k]), q(S_[k])))
