# do ensemble errors on noisy images fall on species whose source silhouettes look alike once blurred?
# similarity of two ids = best correlation of their blurred 16x16 masks over the 3x3 source pairs and a flip
import sys, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
S = sys.argv[1]; c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]
img_id = np.zeros(len(imgs), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; true = img_id[hold]; P = (H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; mz = np.load("masks.npz")
m = F.avg_pool2d(F.avg_pool2d(torch.tensor(mz["mask"]).float()[:, None] / 255, 4), 3, 1, 1); m = m - m.mean((2, 3), keepdim=True)
v = torch.cat([m.flatten(1), m.flip(3).flatten(1)]); v = v / v.norm(dim=1, keepdim=True); n = len(m)
G = v[:n] @ v.T; G = torch.maximum(G[:, :n], G[:, n:])  # mask-by-mask, best over flip
d0 = torch.tensor(mz["dex0"]); Sm = torch.full((1025, 1025), -1.0)
for a in range(3):
    for b in range(3):
        ia = torch.stack([torch.where(d0 == d)[0][a] for d in range(1025)]); ib = torch.stack([torch.where(d0 == d)[0][b] for d in range(1025)]); Sm = torch.maximum(Sm, G[ia][:, ib])
Sm = Sm.numpy(); np.fill_diagonal(Sm, -1); pct = lambda a, b: (Sm[a] < Sm[a, b]).mean()  # how the confuser ranks among all species by likeness to the true one
im = imgs[hold].astype(np.float32); med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1)
snr = (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1); noisy = snr <= np.quantile(snr, .3)
g = P.argmax(1); W = g != true; rs = np.random.RandomState(0)
for nm, sel in [("errors on the noisiest 30%", W & noisy), ("errors on the other 70%", W & ~noisy)]:
    t, gg = dex[true[sel]] - 1, dex[g[sel]] - 1; pc = np.array([pct(a, b) for a, b in zip(t, gg)]); sim = Sm[t, gg]
    print("%s: n=%d | likeness of confuser to true species: median %.3f | confuser is the single most alike species %.3f, in the 10 most alike %.3f, in the 50 most alike %.3f | median percentile %.3f" % (nm, sel.sum(), np.median(sim), (pc >= 1 - 1.5 / 1025).mean(), (pc >= 1 - 10.5 / 1025).mean(), (pc >= 1 - 50.5 / 1025).mean(), np.median(pc)))
r = rs.randint(0, 1025, (5000, 2)); print("random species pairs: median likeness %.3f; 10th most alike species has median likeness %.3f" % (np.median(Sm[r[:, 0], r[:, 1]]), np.median(np.sort(Sm, 1)[:, -10])))
# are noisy-image errors more frequent for species with a close look-alike?
nn = np.sort(Sm, 1)[:, -1]; e = np.bincount(dex[true[W & noisy]] - 1, minlength=1025) / np.maximum(np.bincount(dex[true[noisy]] - 1, minlength=1025), 1)
qs = np.quantile(nn, [0, .25, .5, .75, 1]); print("error rate on noisy images by quartile of the species' nearest look-alike likeness:", " ".join("%.3f" % (W & noisy)[np.isin(dex[true] - 1, np.where((nn >= lo) & (nn <= hi))[0]) & noisy].mean() for lo, hi in zip(qs[:-1], qs[1:])))
