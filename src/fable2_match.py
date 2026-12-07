# generative matcher on the known source silhouettes: for each held-out image, score the ensemble's top-10 ids by
# the best normalized correlation of the image with each id's 3 source masks over flip, rotation, scale and shift
# (cropping handled: the template norm is taken inside the image window). usage: fable2_match.py SCRATCH NQ_noisy NQ_rand
import sys, time, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
torch.set_num_threads(8); S = sys.argv[1]; NN, NR = int(sys.argv[2]), int(sys.argv[3])
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]
img_id = np.zeros(len(imgs), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; true = img_id[hold]
P = (H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3; P /= P.sum(1, keepdims=True)
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
mz = np.load("masks.npz"); MK = torch.tensor(mz["mask"]).float() / 255; MK = F.avg_pool2d(MK[:, None], 3, 1, 1)  # light blur
midx = np.zeros((1026, 3), int)
for d in range(1025): midx[d + 1] = np.where(mz["dex0"] == d)[0][:3]
im = imgs[hold].astype(np.float32); med = np.stack([ndimage.median_filter(x, 3) for x in im]); noise = np.abs(im - med).reshape(len(im), -1).mean(1)
f = med.reshape(len(im), -1); snr = (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (noise + 1)
q = np.quantile(snr, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(q, snr, side="right") - 1, 0, 9)
rank = (P > P[np.arange(len(P)), true][:, None]).sum(1)
print("ensemble by contrast/noise decile (0 = noisiest): top1 | top5 | top10")
for d in range(10): print("  decile %d: %.3f | %.3f | %.3f" % (d, (rank[dec == d] < 1).mean(), (rank[dec == d] < 5).mean(), (rank[dec == d] < 10).mean()))
ANG = np.deg2rad(np.arange(-48, 49, 6)); SZ = np.arange(0.55, 1.26, 0.07)
TH = torch.tensor(np.array([[[2 / s * np.cos(t) * fl, -2 / s * np.sin(t), 0], [2 / s * np.sin(t) * fl, 2 / s * np.cos(t), 0]] for fl in (1, -1) for t in ANG for s in SZ]), dtype=torch.float32)
NP_ = len(TH); GRID = F.affine_grid(TH, (NP_, 1, 64, 64), align_corners=False)
box = torch.zeros(64, 64); box[16:48, 16:48] = 1; FB = torch.fft.rfft2(box).conj()
def dark(raw):
    x = torch.tensor(raw).float().flatten() / 255; lo, hi = x.quantile(0.02), x.quantile(0.98); x = x.clamp(lo, hi); d = (x.median() - x); return (d - d.mean()).view(32, 32)
def score(raw, ids):  # best ncc per candidate id
    x = dark(raw); x64 = torch.zeros(64, 64); x64[16:48, 16:48] = x; FX = torch.fft.rfft2(x64).conj(); xn = x.norm(); out = []
    for j in ids:
        m = MK[midx[dex[j]]]  # (3,1,64,64): the 3 source masks of the mapped species
        t = F.grid_sample(m.repeat_interleave(NP_, 0), GRID.repeat(3, 1, 1, 1), align_corners=False)[:, 0]  # (3P,64,64)
        Ft = torch.fft.rfft2(t); C = torch.fft.irfft2(Ft * FX, s=(64, 64)); St = torch.fft.irfft2(Ft * FB, s=(64, 64)); St2 = torch.fft.irfft2(torch.fft.rfft2(t * t) * FB, s=(64, 64))
        var = (St2 - St ** 2 / 1024).clamp(min=1e-6); ncc = C / (xn * var.sqrt()); ok = (St >= 0.6 * t.sum((1, 2), keepdim=True)) & (var > 1.0)
        out.append(torch.where(ok, ncc, torch.full_like(ncc, -1.0)).max().item())
    return out
rs = np.random.RandomState(0); qn = rs.choice(np.where(dec == 0)[0], NN, replace=False); qr = rs.choice(len(hold), NR, replace=False); qi = np.concatenate([qn, qr])
top = np.argsort(-P[qi], 1)[:, :10]; t0 = time.time(); sc = np.zeros((len(qi), 10))
for k, i in enumerate(qi):
    sc[k] = score(imgs[hold[i]], top[k])
    if k in (5, 50) or k % 200 == 199: print("query", k + 1, "%.0fs" % (time.time() - t0), flush=True)
np.savez(S + "/match_scores.npz", sc=sc, qi=qi, top=top, true=true[qi], nn=NN)
