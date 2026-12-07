# is the best sharpening power the same at every noise level? nll-optimal power by noise decile on held-out images,
# then end to end with a per-image power (chosen on half the held-out images, applied to all images by their snr)
# usage: fableB_calib.py SCRATCH
import sys, os, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]
def snr(im):
    med = ndimage.median_filter(im, (1, 3, 3)); f = np.sort(med.reshape(len(im), -1), 1); return (f[:, 921] - f[:, 102]) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
if not os.path.exists(S + "/snr_all.npy"):
    im = c["imgs"]; np.save(S + "/snr_all.npy", np.concatenate([snr(im[k:k + 20000].astype(np.float32)) for k in range(0, len(im), 20000)]))
sn = np.load(S + "/snr_all.npy"); q = np.quantile(sn[hi], np.linspace(0, 1, 11)); q[0], q[-1] = -1, 1e9; dec_all = np.searchsorted(q, sn, side="right") - 1; dec = dec_all[hi]
print("share of all images per held-out noise decile:", np.round(np.bincount(dec_all, minlength=10) / len(sn), 3))
E = np.load(S + "/ens6.npy").astype(np.float32); Ph = torch.tensor(E[hi]); yt = torch.tensor(hid).long()
powers = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
def nll(P, m, s):
    Q = P[m] ** s; Q /= Q.sum(1, keepdim=True); return -Q[torch.arange(len(Q)), yt[m]].clamp(min=1e-6).log().mean().item()
half = np.random.RandomState(0).rand(len(hi)) < 0.5; best = {}
print("decile (noisiest first): top-1, nll by power", powers)
for d in range(10):
    m = dec == d; r = [nll(Ph, torch.tensor(m), s) for s in powers]; ra = [nll(Ph, torch.tensor(m & half), s) for s in powers]; rb = [nll(Ph, torch.tensor(m & ~half), s) for s in powers]
    best[d] = (powers[int(np.argmin(r))], powers[int(np.argmin(ra))], powers[int(np.argmin(rb))])
    print(d, "%.3f" % (Ph[m].argmax(1) == yt[m]).float().mean(), " ".join("%.3f" % x for x in r), "best all/A/B", best[d])
r = [nll(Ph, torch.ones(len(hi), dtype=torch.bool), s) for s in powers]; print("all", " ".join("%.3f" % x for x in r))
def e2e(pw, tag):  # pw: power per image
    P = torch.tensor(E)[:, 1:] ** torch.tensor(pw, dtype=torch.float32)[:, None]; P /= P.sum(1, keepdim=True); v, i = P.topk(20, 1); p, mp, cf = soft(v, i + 1); return score(p, mp, tag)
s0, e0 = e2e(np.full(len(sn), 2.0), "power 2 everywhere")
for k, nm in ((0, "per-decile nll-best power (chosen on all held-out images: optimistic)"), (1, "per-decile power chosen on half A"), (2, "per-decile power chosen on half B")):
    s, e = e2e(np.array([best[d][k] for d in range(10)])[dec_all], nm); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
for lo, hi_ in ((1.5, 2.5), (1.5, 3.0), (2.0, 3.0), (1.25, 3.0), (2.5, 1.5)):
    s, e = e2e(np.linspace(lo, hi_, 10)[dec_all], f"power linear in decile from {lo} (noisiest) to {hi_} (cleanest)"); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
