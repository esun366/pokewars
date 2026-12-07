# measure the real generator's geometry: fit the TRUE species' art/home mask to clean real images (flip, rotation,
# size, shift) and read off the fitted parameters; run the same estimator on our renders to compare like with like
# usage: fable7_pose.py N
import sys, time, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
sys.path.insert(0, "src")
import sprites; sprites.dev = "cpu"
torch.set_num_threads(8); torch.manual_seed(0); N = int(sys.argv[1]); rs = np.random.RandomState(0)
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]; ids = np.zeros(len(imgs), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; trust = np.load("trust.npz")["dex"]; mz = np.load("masks.npz")
MK = torch.tensor(mz["mask"]).float() / 255; rows = {d: np.where((mz["dex0"] == d) & (mz["source"] < 2))[0] for d in range(1025)}
ANG = np.arange(-90, 91, 5); SZ = np.arange(0.40, 1.61, 0.05); FL = (1, -1)
P = [(fl, a, s) for fl in FL for a in ANG for s in SZ]
TH = torch.tensor(np.array([[[2 / s * np.cos(np.deg2rad(a)) * fl, -2 / s * np.sin(np.deg2rad(a)), 0], [2 / s * np.sin(np.deg2rad(a)) * fl, 2 / s * np.cos(np.deg2rad(a)), 0]] for fl, a, s in P]), dtype=torch.float32)
GRID = F.affine_grid(TH, (len(P), 1, 64, 64), align_corners=False); box = torch.zeros(64, 64); box[16:48, 16:48] = 1; FB = torch.fft.rfft2(box).conj()
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
def fit(raw, masks):
    x = torch.tensor(raw).float().flatten() / 255; x = x.clamp(x.quantile(0.02), x.quantile(0.98)); d = x.median() - x; d = (d - d.mean()).view(32, 32)
    x64 = torch.zeros(64, 64); x64[16:48, 16:48] = d; FX = torch.fft.rfft2(x64).conj(); best = (-1,)
    for m in masks:
        t = F.grid_sample(F.avg_pool2d(m[None, None], 3, 1, 1).expand(len(P), 1, 64, 64), GRID, align_corners=False)[:, 0]; Ft = torch.fft.rfft2(t)
        C = torch.fft.irfft2(Ft * FX, s=(64, 64)); St = torch.fft.irfft2(Ft * FB, s=(64, 64)); St2 = torch.fft.irfft2(torch.fft.rfft2(t * t) * FB, s=(64, 64)); var = (St2 - St ** 2 / 1024).clamp(min=1e-6)
        tot = t.sum((1, 2), keepdim=True); ncc = torch.where((St >= 0.4 * tot) & (var > 1), C / (d.norm() * var.sqrt()), torch.full_like(C, -1.0)); v, ix = ncc.flatten().max(0)
        if v.item() > best[0]:
            p, sy, sx = ix.item() // 4096, (ix.item() % 4096) // 64, ix.item() % 64; tw = torch.roll(t[p], (-sy, -sx), (0, 1))[16:48, 16:48]
            sm = torch.tensor(ndimage.gaussian_filter(torch.tensor(raw).float().numpy(), 0.8)); bg, fg = sm.quantile(0.9), sm.quantile(0.03); dk = (bg - sm) / (bg - fg).clamp(min=1)
            inside = tw > 0.8; miss = ((dk < 0.3) & inside).float().sum() / inside.float().sum().clamp(min=1)
            fit.tw = tw.clone(); best = (v.item(), P[p][1], P[p][2], ((sy + 32) % 64 - 32), ((sx + 32) % 64 - 32), (St.flatten()[ix] / tot[p, 0, 0]).item(), miss.item())
    return best
def report(nm, R):
    R = np.array(R); good = R[:, 0] > 0.85; G = R[good]; q = lambda v, qs=(.01, .05, .25, .5, .75, .95, .99): np.round(np.quantile(v, qs), 2)
    print("%s: n=%d, fits with ncc > 0.85: %d (median ncc %.3f)" % (nm, len(R), good.sum(), np.median(R[:, 0])))
    print("   rotation deg, quantiles 1/5/25/50/75/95/99: %s; share beyond +-45: %.3f, beyond +-30: %.3f" % (q(G[:, 1]), (np.abs(G[:, 1]) > 47).mean(), (np.abs(G[:, 1]) > 32).mean()))
    print("   object size (1 = mask fills the frame): %s" % q(G[:, 2])); print("   shift px, vertical: %s horizontal: %s" % (q(G[:, 3]), q(G[:, 4])))
    print("   share of the silhouette inside the frame: %s; share under 0.9: %.3f" % (q(G[:, 5]), (G[:, 5] < 0.9).mean()))
    print("   share of the fitted silhouette that is not dark (occlusion): %s; images with more than 10%% missing: %.3f, more than 25%%: %.3f" % (q(G[:, 6]), (G[:, 6] > 0.10).mean(), (G[:, 6] > 0.25).mean()), flush=True)
li = np.where((ids > 0) & np.isin(dex[ids], trust))[0]; cand = rs.choice(li, 6 * N, replace=False); s = snr(imgs[cand].astype(np.float32)); pick = cand[s >= np.quantile(s, .6)][:N]; t0 = time.time()
R, TW = [], []
for i in pick: R.append(fit(imgs[i], MK[rows[dex[ids[i]] - 1]])); TW.append(fit.tw)
print("real fits done %.0fs" % (time.time() - t0), flush=True); report("REAL clean images", R)
sel = np.where((mz["source"] < 2) & np.isin(mz["dex0"] + 1, trust))[0]; xs, j = sprites.render_silhouettes(MK[sel][:, None], 6 * N); xr = (xs[:, 0] * 255).round().numpy().astype(np.uint8); sr = snr(xr.astype(np.float32)); keep = np.where(sr >= np.quantile(s, .6))[0][:N]
R2, TW2 = [], []
for k in keep: R2.append(fit(xr[k], MK[rows[mz["dex0"][sel[j[k]]]]])); TW2.append(fit.tw)
report("OUR RENDERS, same clean range", R2)
# montage of fits for a look: image above fitted template; worst, middle and best real fits, then worst render fits
if len(sys.argv) > 2:
    from PIL import Image
    def strip(im_list, tw_list, order): return np.concatenate([np.concatenate([np.pad(im_list[k].astype(np.float32), 1), np.pad((1 - tw_list[k].numpy()) * 255, 1)], 0) for k in order], 1)
    o = np.argsort([r[0] for r in R]); o2 = np.argsort([r[0] for r in R2]); n = len(o)
    rows_ = [strip([imgs[i] for i in pick], TW, o[:20]), strip([imgs[i] for i in pick], TW, o[n // 4:n // 4 + 20]), strip([imgs[i] for i in pick], TW, o[-20:]), strip([xr[k] for k in keep], TW2, o2[:20])]
    im = np.concatenate(rows_, 0).clip(0, 255).astype(np.uint8); Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST).save(sys.argv[2])
    print("real ncc quantiles 5/25/50/75/95:", np.round(np.quantile([r[0] for r in R], [.05, .25, .5, .75, .95]), 3), "render:", np.round(np.quantile([r[0] for r in R2], [.05, .25, .5, .75, .95]), 3))
