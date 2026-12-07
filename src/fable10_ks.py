# fable9_ks.py for the level renderer: KS distance per image statistic, real against render_lv, overall and inside each noise level
# usage: fable10_ks.py [N]
import sys, ast, numpy as np, torch
from scipy import ndimage
from scipy.stats import ks_2samp, kurtosis
sys.path.insert(0, "src")
import fable10_render as fr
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
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
R = stats(c["imgs"][rs.choice(len(c["imgs"]), N, replace=False)].astype(np.float32)); mz = np.load("fable10_masks.npz"); mk = torch.tensor(mz["mask"]).float()[:, None] / 255
xs, _ = fr.render_lv(mk, N, torch.tensor(np.load("fable10_maskw.npy"))); S_ = stats((xs[:, 0] * 255).round().numpy().astype(np.float32)); q = lambda v: np.round(np.quantile(v, [.05, .25, .5, .75, .95]), 3)
cut = np.quantile(R["noise_bg"], [0.11, 0.45]); lr, ls = np.searchsorted(cut, R["noise_bg"]), np.searchsorted(cut, S_["noise_bg"]); print("level cuts on noise_bg", cut, "render shares", np.bincount(ls) / len(ls))
for L, nm in ((None, "ALL"), (0, "EASY"), (1, "MEDIUM"), (2, "HARD")):
    a = {k: v[lr == L] if L is not None else v for k, v in R.items()}; b = {k: v[ls == L] if L is not None else v for k, v in S_.items()}; print(nm)
    for k in sorted(a, key=lambda k: -ks_2samp(a[k], b[k])[0])[:9]: print("   %-18s KS %.3f | real %s | render %s" % (k, ks_2samp(a[k], b[k])[0], q(a[k]), q(b[k])))
