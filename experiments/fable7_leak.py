# leak hunt: noise fingerprints, per-id image statistics, within-row parameter sharing, object size vs real height,
# total degree per id, row order, filenames, and pixel-space twins. usage: fable7_leak.py SCRATCH
import sys, os, hashlib, numpy as np, pandas as pd, torch
from scipy import ndimage
from scipy.stats import spearmanr
torch.set_num_threads(8); S = sys.argv[1]; c = np.load("cache.npz"); imgs = c["imgs"]; lab = c["id1"] >= 0; rs = np.random.RandomState(0)
tr1, tr2, te1, te2, id1, id2 = (c[k] for k in ["tr1", "tr2", "te1", "te2", "id1", "id2"])
ids = np.zeros(len(imgs), int); ids[tr1[lab]] = id1[lab]; ids[tr2[lab]] = id2[lab]; li = np.where(ids > 0)[0]
def resid(ix): x = imgs[ix].astype(np.float32); return x - np.stack([ndimage.median_filter(v, 3) for v in x])
def paircorr(a, b):
    ra, rb = resid(a).reshape(len(a), -1), resid(b).reshape(len(b), -1); ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    cc = (ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-9)
    xa, xb = imgs[a].reshape(len(a), -1), imgs[b].reshape(len(b), -1); sp = ((xa == 255) & (xb == 255)).sum(1) / np.maximum(np.minimum((xa == 255).sum(1), (xb == 255).sum(1)), 1)
    return cc.mean(), np.abs(cc).max(), sp.mean()
print("1. noise fingerprint: mean / max |corr| of noise residuals, and share of 255-pixels in the same place")
r = rs.choice(np.where(lab)[0], 3000, replace=False); print("   same row (img1, img2):      %.4f / %.3f / %.4f" % paircorr(tr1[r], tr2[r]))
od = li[np.lexsort((rs.rand(len(li)), ids[li]))]; k = rs.choice(len(od) - 1, 6000, replace=False); k = k[ids[od[k]] == ids[od[k + 1]]][:3000]; print("   same id, two images:        %.4f / %.3f / %.4f" % paircorr(od[k], od[k + 1]))
k = rs.choice(len(imgs) - 1, 3000, replace=False); print("   adjacent image index:       %.4f / %.3f / %.4f" % paircorr(k, k + 1))
a, b = rs.choice(len(imgs), 3000), rs.choice(len(imgs), 3000); print("   random pairs:               %.4f / %.3f / %.4f" % paircorr(a, b))
r = rs.choice(len(te1), 3000, replace=False); print("   same test row:              %.4f / %.3f / %.4f" % paircorr(te1[r], te2[r]))
# 2. per-image statistics
def stats(ix):
    x = imgs[ix].astype(np.float32); med = np.stack([ndimage.median_filter(v, 3) for v in x]); f = med.reshape(len(x), -1); bg, fg = np.quantile(f, .9, axis=1), np.quantile(f, .03, axis=1)
    g = np.stack([ndimage.gaussian_filter(v, 1.2) for v in x]); m = g < ((bg + fg) / 2)[:, None, None]; area = m.reshape(len(x), -1).mean(1); yy, xx = np.mgrid[0:32, 0:32]
    cx = (m * xx).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1); cy = (m * yy).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1); ext = np.sqrt(((m * (xx - cx[:, None, None]) ** 2).sum((1, 2)) + (m * (yy - cy[:, None, None]) ** 2).sum((1, 2))) / np.maximum(m.sum((1, 2)), 1))
    gy, gx = (f.reshape(-1, 32, 32)[:, -4:].mean((1, 2)) - f.reshape(-1, 32, 32)[:, :4].mean((1, 2))), (f.reshape(-1, 32, 32)[:, :, -4:].mean((1, 2)) - f.reshape(-1, 32, 32)[:, :, :4].mean((1, 2)))
    return dict(background=bg, silhouette=fg, noise=np.abs(x - med).reshape(len(x), -1).mean(1), n255=(x == 255).reshape(len(x), -1).sum(1), n0=(x == 0).reshape(len(x), -1).sum(1), area=area, radius=ext, cx=cx, cy=cy, shade_y=gy, shade_x=gx)
sub = rs.choice(li, 40000, replace=False); st = stats(sub); g = ids[sub]
st["png_bytes"] = np.array([0] * len(sub))  # filled below
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv"); paths = pd.unique(pd.concat([tr.noisy_image1, tr.noisy_image2, te.noisy_image1, te.noisy_image2]))
st["png_bytes"] = np.array([os.path.getsize("data/" + paths[i]) for i in sub]).astype(float)
print("2. share of variance explained by the id (0 = the id does not set it; chance level about 0.026):")
for kname, v in st.items():
    mu = np.bincount(g, v, 1026) / np.maximum(np.bincount(g, minlength=1026), 1); print("   %-11s %.3f" % (kname, 1 - ((v - mu[g]) ** 2).mean() / v.var()))
# 3. within-row sharing
r = rs.choice(np.where(lab)[0], 6000, replace=False); s1, s2 = stats(tr1[r]), stats(tr2[r]); print("3. correlation between the two images of a row:", " ".join("%s %+.3f" % (kname, np.corrcoef(s1[kname], s2[kname])[0, 1]) for kname in ("background", "silhouette", "noise", "n255", "cx", "cy", "shade_y", "shade_x")))
r = rs.choice(len(te1), 6000, replace=False); s1, s2 = stats(te1[r]), stats(te2[r]); print("   test rows:", " ".join("%s %+.3f" % (kname, np.corrcoef(s1[kname], s2[kname])[0, 1]) for kname in ("background", "silhouette", "noise", "n255", "cx", "cy")))
# 4. size vs real height
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; pk = pd.read_csv("ext/pokemon.csv").set_index("id"); mz = np.load("masks.npz"); marea = np.array([(mz["mask"][mz["dex0"] == d] > 127).mean() for d in range(1025)])
mrad = np.bincount(g, st["radius"], 1026)[1:] / np.maximum(np.bincount(g, minlength=1026)[1:], 1); h = np.log(pk.height.reindex(dex[1:]).values); w = np.log(pk.weight.reindex(dex[1:]).values); ma = np.sqrt(marea[dex[1:] - 1])
res = mrad - np.polyval(np.polyfit(ma, mrad, 1), ma); print("4. per-id mean object radius: spearman with sqrt(mask area) %.3f, with log height %.3f, with log weight %.3f; after removing mask area: height %+.3f, weight %+.3f" % (spearmanr(mrad, ma)[0], spearmanr(mrad, h)[0], spearmanr(mrad, w)[0], spearmanr(res, h)[0], spearmanr(res, w)[0]))
# 5. total degree
E = np.load(S + "/ens3_all.npy", mmap_mode="r"); am = lambda ix: np.concatenate([np.asarray(E[ix[s:s + 20000]]).argmax(1) for s in range(0, len(ix), 20000)])
u = ~lab; t1, t2, u1, u2 = am(te1), am(te2), am(tr1[u]), am(tr2[u]); cnt = lambda x: np.bincount(x, minlength=1026)[1:]
trd = cnt(id1[lab]) + cnt(id2[lab]) + cnt(u1) + cnt(u2); ted = cnt(t1) + cnt(t2); tot = trd + ted
print("5. degree per id: train %.1f +- %.1f, test %.1f +- %.1f, total %.1f +- %.1f; corr(train, test) %+.3f (uniform sampling without replacement predicts about %+.3f and total sd about %.1f)" % (trd.mean(), trd.std(), ted.mean(), ted.std(), tot.mean(), tot.std(), np.corrcoef(trd, ted)[0, 1], -np.sqrt(264000 * 80000 / (260800 * 444800.0)), np.sqrt(1024 * .6555 * .3445)))
f1 = cnt(id1[lab]) + cnt(u1) + cnt(t1); idsr = np.arange(1, 1026); print("   total rows as first id minus 0.6555 * (1025 - id): sd %.2f (binomial sd would be %.2f on average)" % ((f1 - 0.6555 * (1025 - idsr)).std(), np.sqrt(((1025 - idsr) * .6555 * .3445).mean())))
# 6. row order
print("6. test row order: adjacent rows with the same predicted first id %.4f (shuffled %.4f); corr(row index, first id) %+.4f; second id %+.4f" % ((t1[1:] == t1[:-1]).mean(), (t1[1:] == rs.permutation(t1)[:-1]).mean(), np.corrcoef(np.arange(len(t1)), t1)[0, 1], np.corrcoef(np.arange(len(t2)), t2)[0, 1]))
bl = np.array_split(t1, 40); print("   mean predicted first id over 40 consecutive blocks of test rows: min %.0f max %.0f (sd of block means %.1f, expected %.1f)" % (min(b.mean() for b in bl), max(b.mean() for b in bl), np.std([b.mean() for b in bl]), t1.std() / np.sqrt(2000)))
# 7. filenames
names = np.array([os.path.basename(p)[:-4] for p in paths]); k = rs.choice(len(paths), 200, replace=False)
print("7. filename == md5(file bytes): %.2f; == md5(pixel bytes): %.2f" % (np.mean([hashlib.md5(open("data/" + paths[i], "rb").read()).hexdigest() == names[i] for i in k]), np.mean([hashlib.md5(imgs[i].tobytes()).hexdigest() == names[i] for i in k])))
nv = np.array([int(n[:8], 16) for n in names[li]]); od = np.argsort(names[li]); sid = ids[li][od]
print("   labeled images sorted by filename: adjacent same id %.5f (chance %.5f); corr(first 32 bits of the name, id) %+.4f; id variance explained by first hex digit %.5f" % ((sid[1:] == sid[:-1]).mean(), 1 / 1025, np.corrcoef(nv, ids[li])[0, 1], 1 - np.mean([(ids[li][nv >> 28 == d] - ids[li][nv >> 28 == d].mean()) ** 2 for d in range(16)] and [((ids[li][nv >> 28 == d] - ids[li][nv >> 28 == d].mean()) ** 2).mean() for d in range(16)]) / ids[li].var()))
# 8. pixel-space twins
hold = np.load("split.npz")["hold_img"]; trn = np.setdiff1d(li, hold)
def vec(ix):
    x = torch.tensor(np.stack([ndimage.gaussian_filter(v.astype(np.float32), 1.0) for v in imgs[ix]])).flatten(1); x = x - x.mean(1, keepdim=True); return x / x.norm(dim=1, keepdim=True)
q = rs.choice(hold, 1500, replace=False); Vq, Vt = vec(q), vec(trn); sim = Vq @ Vt.T; tid = torch.tensor(ids[trn]); same = tid[None, :] == torch.tensor(ids[q])[:, None]
best, bi = sim.max(1); bs = torch.where(same, sim, torch.full_like(sim, -1)).max(1).values; bo = torch.where(~same, sim, torch.full_like(sim, -1)).max(1).values
print("8. pixel-space nearest neighbour (blurred, no pose search) among %d training images: 1-NN has the right id %.3f; best same-id similarity quantiles 5/50/95/99: %s; best other-id: %s; share with a same-id match above 0.95: %.3f" % (len(trn), (tid[bi] == torch.tensor(ids[q])).float().mean(), np.round(np.quantile(bs.numpy(), [.05, .5, .95, .99]), 3), np.round(np.quantile(bo.numpy(), [.05, .5, .95, .99]), 3), (bs > 0.95).float().mean()))
