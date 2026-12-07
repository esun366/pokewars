# do held-out errors concentrate on species? per-species error of cls_s51_split_r4split.pt (small tta) on the 15,541
# held-out images, split-half reliability, a chance baseline, traits of hard species, and hard_weights.npy for renders
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm, tta_views
dev = "cuda"; c = np.load("cache.npz"); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]
ids = np.zeros(len(c["imgs"]), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]; true = ids[hold]
net = make_net(1026, 1.5).to(dev); net.load_state_dict(torch.load("cls_s51_split_r4split.pt", map_location=dev)); net.eval(); out = []
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for k in range(0, len(hold), 2048):
        v = tta_views(norm(torch.tensor(c["imgs"][hold[k:k + 2048]]).to(dev)[:, None]), "small"); out.append((sum(F.softmax(net(u).float(), 1) for u in v) / len(v)).cpu())
P = torch.cat(out).numpy(); g = P.argmax(1); W = g != true; soft = 1 - P[np.arange(len(P)), true]
n = np.bincount(true, minlength=1026)[1:]; e = np.bincount(true, W, 1026)[1:]; s = np.bincount(true, soft, 1026)[1:]
print("top-1 %.4f, errors %d, held-out images per species %d to %d" % (1 - W.mean(), W.sum(), n.min(), n.max()))
rs = np.random.RandomState(0); top = lambda x, f: np.sort(x)[::-1][:int(f * 1025)].sum() / x.sum()
null = np.array([[top(rs.binomial(n, W.mean()), f) for f in (.05, .1, .2)] for _ in range(300)]).mean(0)
print("share of errors on the worst 5%% / 10%% / 20%% of species: %.3f / %.3f / %.3f | if every species had the same error rate: %.3f / %.3f / %.3f" % (top(e, .05), top(e, .1), top(e, .2), *null))
print("species with zero errors: %d (chance %.0f); with >= 3 errors: %d (chance %.0f); with >= 5: %d (chance %.1f)" % ((e == 0).sum(), np.mean([(rs.binomial(n, W.mean()) == 0).sum() for _ in range(200)]), (e >= 3).sum(), np.mean([(rs.binomial(n, W.mean()) >= 3).sum() for _ in range(200)]), (e >= 5).sum(), np.mean([(rs.binomial(n, W.mean()) >= 5).sum() for _ in range(200)])))
h = np.arange(len(hold)) % 2 == 0; ra = np.bincount(true[h], soft[h], 1026)[1:] / np.maximum(np.bincount(true[h], minlength=1026)[1:], 1); rb = np.bincount(true[~h], soft[~h], 1026)[1:] / np.maximum(np.bincount(true[~h], minlength=1026)[1:], 1)
r = np.corrcoef(ra, rb)[0, 1]; rel = 2 * r / (1 + r); print("split-half correlation of per-species soft error %.3f -> reliability of the full estimate %.3f" % (r, rel))
# shrunk per-species error rate: observed soft error pulled toward the mean by the reliability
rate = s / n; mu = soft.mean(); shr = mu + rel * (rate - mu)
# confusion pairs
u, cn = np.unique(np.minimum(true[W], g[W]) * 1026 + np.maximum(true[W], g[W]), return_counts=True); od = np.argsort(-cn)
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
print("distinct confused pairs %d of %d errors; pairs seen >= 2 times: %d covering %.3f of errors; top pairs (dex, dex, count): %s" % (len(u), W.sum(), (cn >= 2).sum(), cn[cn >= 2].sum() / W.sum(), [(int(dex[u[k] // 1026]), int(dex[u[k] % 1026]), int(cn[k])) for k in od[:8]]))
# traits per species from masks
mz = np.load("masks.npz"); M = torch.tensor(mz["mask"]).float() / 255; d0 = mz["dex0"]; idx = np.stack([np.where(d0 == d)[0][:3] for d in range(1025)])
area = M.flatten(1).mean(1).numpy(); bw = (M > 0.5).float(); per = ((bw[:, 1:] != bw[:, :-1]).flatten(1).sum(1) + (bw[:, :, 1:] != bw[:, :, :-1]).flatten(1).sum(1)).numpy(); comp = 4 * np.pi * bw.flatten(1).sum(1).numpy() / np.maximum(per, 1) ** 2
m = F.avg_pool2d(F.avg_pool2d(M[:, None], 4), 3, 1, 1); m = m - m.mean((2, 3), keepdim=True); vv = torch.cat([m.flatten(1), m.flip(3).flatten(1)]); vv = vv / vv.norm(dim=1, keepdim=True); G = vv[:3075] @ vv.T; G = torch.maximum(G[:, :3075], G[:, 3075:]).numpy()
own = np.array([min(G[i[0], i[1]], G[i[0], i[2]], G[i[1], i[2]]) for i in idx]); Gs = G.copy()
for i in idx: Gs[np.ix_(i, i)] = -1
alike = np.array([Gs[i].max() for i in idx])  # most similar mask of any other species
trust = np.isin(np.arange(1, 1026), np.load("trust.npz")["dex"]); sp = dex[1:] - 1  # species index per anon id 1..1025
from scipy.stats import spearmanr
for nm, t in [("silhouette area (mean of 3 sources)", area[idx].mean(1)), ("compactness (1 = disc)", comp[idx].mean(1)), ("agreement among own 3 sources (min)", own), ("likeness to nearest other species", alike), ("mapping trusted", trust.astype(float))]:
    x = t[sp]; q = np.quantile(x, [0, .25, .5, .75, 1]); print("  %-38s spearman with species error %+.3f | error rate by quartile: %s" % (nm, spearmanr(x, rate)[0], " ".join("%.3f" % (e[(x >= lo) & (x <= hi)].sum() / n[(x >= lo) & (x <= hi)].sum()) for lo, hi in zip(q[:-1], q[1:]))))
print("  untrusted-mapping species: %d, error rate %.3f against %.3f for trusted" % ((~trust[sp]).sum(), e[~trust[sp]].sum() / max(n[~trust[sp]].sum(), 1), e[trust[sp]].sum() / n[trust[sp]].sum()))
# weights per masks.npz row: shrunk species error rate, floored at half the mean rate
wsp = np.maximum(shr, 0.5 * mu); wrow = np.zeros(3075); wrow[idx[sp].flatten()] = np.repeat(wsp, 3); wrow /= wrow.sum(); np.save("hard_weights.npy", wrow.astype(np.float32))
hardset = np.argsort(-shr)[:102]; print("weights: max/min ratio %.1f; renders going to the 102 hardest species (10%%): %.3f (uniform 0.100); to the hardest 20%%: %.3f" % (wsp.max() / wsp.min(), wsp[hardset].sum() / wsp.sum(), np.sort(wsp)[::-1][:205].sum() / wsp.sum()))
print("hardest species (dex: errors/images):", [(int(dex[k + 1]), "%d/%d" % (e[k], n[k])) for k in np.argsort(-shr)[:15]])
