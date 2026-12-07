# kNN label propagation in embedding space: each held-out image's probs combined with the probs of its nearest
# neighbours among all other embedded images (labels never used). settings picked on one half, scored on the other
import sys, itertools, numpy as np, torch
from scipy import ndimage
torch.set_num_threads(10); S = sys.argv[1]; z = np.load(S + "/emb51.npz"); idx, nh = z["idx"], int(z["nh"])
c = np.load("cache.npz"); lab = c["id1"] >= 0; img_id = np.zeros(len(c["imgs"]), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
true = img_id[idx[:nh]]; E = torch.tensor(z["E"].astype(np.float32)); E = E / E.norm(dim=1, keepdim=True); P = torch.tensor(z["P"].astype(np.float32))
im = c["imgs"][idx[:nh]].astype(np.float32); med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(nh, -1)
snr = (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(nh, -1).mean(1) + 1); noisy = snr <= np.quantile(snr, .1)
K = 50; sim, nb = [], []
for k in range(0, nh, 2000):
    s = E[k:min(k + 2000, nh)] @ E.T; s[torch.arange(len(s)), torch.arange(k, k + len(s))] = -1; v, i = s.topk(K, 1); sim.append(v); nb.append(i)
sim, nb = torch.cat(sim), torch.cat(nb); Ph = P[:nh]; conf = P.max(1).values; t = torch.tensor(true)
base = (Ph.argmax(1) == t).numpy(); print("pool %d images; model alone: top-1 %.4f, noisiest decile %.4f" % (len(idx), base.mean(), base[noisy].mean()))
nbt = torch.tensor(np.concatenate([true, np.zeros(len(idx) - nh, int)]))[nb]; isheld = nb < nh
print("nearest neighbour similarity: median %.3f; among held-out neighbours, share with the same true id: 1st %.3f, first 10 %.3f" % (sim[:, 0].median(), (nbt[:, 0] == t)[isheld[:, 0]].float().mean(), (nbt[:, :10] == t[:, None])[isheld[:, :10]].float().mean()))
def prop(k, tau, lam, cmin, geo):
    w = torch.exp((sim[:, :k] - sim[:, :1]) / tau) * (conf[nb[:, :k]] >= cmin); w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
    q = (w[:, :, None] * P[nb[:, :k]]).sum(1)
    out = Ph.clamp(min=1e-6).log() + lam * q.clamp(min=1e-6).log() if geo else Ph + lam * q
    return out
half = np.arange(nh) % 2 == 0; res = {}
for k, tau, lam, cmin, geo in itertools.product((5, 10, 20, 50), (0.02, 0.05, 1e9), (0.3, 1, 3), (0, 0.9), (False, True)):
    res[(k, tau, lam, cmin, geo)] = (prop(k, tau, lam, cmin, geo).argmax(1) == t).numpy()
out = np.zeros(nh, bool)
for h in (half, ~half):
    b = max(res, key=lambda s: res[s][h].mean()); out[~h] = res[b][~h]; print("picked on one half: k=%d tau=%g weight=%g min neighbour confidence=%g log-mix=%s -> that half %.4f, other half %.4f (model alone %.4f)" % (*b, res[b][h].mean(), res[b][~h].mean(), base[~h].mean()))
print("cross-checked: top-1 %.4f (model alone %.4f) | noisiest decile %.4f (alone %.4f) | fixed %d, broke %d" % (out.mean(), base.mean(), out[noisy].mean(), base[noisy].mean(), (out & ~base).sum(), (~out & base).sum()))
bn = max(res, key=lambda s: res[s][noisy & half].mean()); print("best setting for the noisiest decile, picked on one half: %s -> other half noisy %.4f (alone %.4f)" % (bn, res[bn][noisy & ~half].mean(), base[noisy & ~half].mean()))
