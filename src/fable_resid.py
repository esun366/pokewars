# residuals of the true-id matchup model (out of fold): noise-like or structured, image-dependent or not
import sys, numpy as np
sys.path.insert(0, "src")
from realfeat import real_features, effectiveness
S = sys.argv[1]; c = np.load("cache.npz"); lab = np.where(c["id1"] >= 0)[0]
a, b, y = c["id1"][lab], c["id2"][lab], c["y"][lab]; m1, m2 = c["tr1"][lab], c["tr2"][lab]
o = np.load(S + "/oof.npz"); pred = o["pred"]; r = y - pred; se = r ** 2
print("oof rmse %.4f mse %.4f n=%d" % (np.sqrt(se.mean()), se.mean(), len(r)))
p = np.clip(pred / 10, 0, 1); print("binomial noise floor if 1024 independent battles: mse %.4f (rmse %.3f)" % ((100 * p * (1 - p) / 1024).mean(), np.sqrt((100 * p * (1 - p) / 1024).mean())))
sat = (y == 0) | (y == 10); print("saturated rows (y in {0,10}): frac %.3f rmse %.3f share of SE %.3f | interior rmse %.3f" % (sat.mean(), np.sqrt(se[sat].mean()), se[sat].sum() / se.sum(), np.sqrt(se[~sat].mean())))
for lo, hi in [(0, .5), (.5, 2), (2, 4), (4, 6), (6, 8), (8, 9.5), (9.5, 10.01)]:
    m = (y >= lo) & (y < hi); print("  y in [%.1f, %.1f): n=%d rmse %.3f bias %.3f share SE %.3f" % (lo, hi, m.sum(), np.sqrt(se[m].mean()), r[m].mean(), se[m].sum() / se.sum()))
print("abs residual quantiles 50/90/99/99.9: %s ; share of SE from |r|>2: %.3f, >1: %.3f" % (np.round(np.quantile(np.abs(r), [.5, .9, .99, .999]), 3), se[np.abs(r) > 2].sum() / se.sum(), se[np.abs(r) > 1].sum() / se.sum()))
# per-id concentration
pid = (np.bincount(a, se, 1026) + np.bincount(b, se, 1026))[1:]; print("share of SE touching the worst 50 ids (of 1025): %.3f; worst 10: %.3f" % (np.sort(pid)[::-1][:50].sum() / pid.sum(), np.sort(pid)[::-1][:10].sum() / pid.sum()))
# image dependence: residual from the shared entity's point of view
def pairs_corr(key):
    # rows grouped by key (image or id); correlation of oriented residuals between two random rows of a group
    k = np.concatenate([key[0], key[1]]); v = np.concatenate([r, -r]); row = np.concatenate([np.arange(len(r))] * 2)
    od = np.argsort(k, kind="stable"); k, v, row = k[od], v[od], row[od]; same = (k[1:] == k[:-1]) & (row[1:] != row[:-1])
    return np.corrcoef(v[:-1][same], v[1:][same])[0, 1], same.sum()
ci, ni = pairs_corr((m1, m2)); rs = np.random.RandomState(0)
# same id, different image: shuffle rows within id
k = np.concatenate([a, b]); v = np.concatenate([r, -r]); im = np.concatenate([m1, m2]); od = np.lexsort((rs.rand(len(k)), k)); k, v, im = k[od], v[od], im[od]
same = (k[1:] == k[:-1]) & (im[1:] != im[:-1]); cid = np.corrcoef(v[:-1][same], v[1:][same])[0, 1]
print("residual correlation between two rows sharing the SAME IMAGE: %.4f (n=%d pairs) | same id, different image: %.4f (n=%d)" % (ci, ni, cid, same.sum()))
# residual vs image-level features (deviation from the id mean)
imgs = c["imgs"]; used = np.unique(np.concatenate([m1, m2])); f = np.zeros(len(imgs)); f[used] = (imgs[used] < 110).reshape(len(used), -1).mean(1)
g = np.zeros(len(imgs)); g[used] = imgs[used].reshape(len(used), -1).std(1)
img_id = np.zeros(len(imgs), int); img_id[m1] = a; img_id[m2] = b
for nm, ft in [("dark area", f), ("pixel std", g)]:
    mu = np.bincount(img_id[used], ft[used], 1026) / np.maximum(np.bincount(img_id[used], minlength=1026), 1); dv = ft - mu[img_id]
    print("  corr(residual, image-level %s deviation of img1) %.4f, of img2 %.4f" % (nm, np.corrcoef(r, dv[m1])[0, 1], np.corrcoef(r, dv[m2])[0, 1]))
# real features
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; types, stats, chart = real_features(); eff = effectiveness(types, chart)
sa, sb = stats[dex[a]], stats[dex[b]]; mid = ~sat
print("interior rows: mean residual when a faster %.3f, b faster %.3f, tie %.3f" % (r[mid & (sa[:, 5] > sb[:, 5])].mean(), r[mid & (sa[:, 5] < sb[:, 5])].mean(), r[mid & (sa[:, 5] == sb[:, 5])].mean()))
print("rmse by speed relation: a faster %.3f b faster %.3f tie %.3f (n tie %d)" % (np.sqrt(se[sa[:, 5] > sb[:, 5]].mean()), np.sqrt(se[sa[:, 5] < sb[:, 5]].mean()), np.sqrt(se[sa[:, 5] == sb[:, 5]].mean()), (sa[:, 5] == sb[:, 5]).sum()))
eab, eba = eff[dex[a], dex[b]], eff[dex[b], dex[a]]
for e in (0, .25, .5, 1, 2, 4):
    m = eab == e
    if m.sum() > 50: print("  eff a->b = %g: n=%d rmse %.3f bias %.3f" % (e, m.sum(), np.sqrt(se[m].mean()), r[m].mean()))
# how well do raw real features explain the residual: ridge on simple pair features
X = np.concatenate([sa, sb, sa - sb, np.log2(eab + .125)[:, None], np.log2(eba + .125)[:, None], (sa[:, 5:6] > sb[:, 5:6]) * 1.0], 1); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
tr = o["fold"] != 0; w = np.linalg.lstsq(X[tr].T @ X[tr] + 10 * np.eye(X.shape[1]), X[tr].T @ r[tr], rcond=None)[0]
print("linear fit of residual on real stats/type features: held-out R2 %.4f" % (1 - ((r[~tr] - X[~tr] @ w) ** 2).mean() / (r[~tr] ** 2).mean()))
# y structure
wins = np.round(y * 204.8).astype(int); print("y facts: frac odd wins %.4f; frac wins in {0,2048} %.4f; frac wins exactly 1024 %.4f; most common interior values %s" % ((wins % 2).mean(), sat.mean(), (wins == 1024).mean(), np.argsort(-np.bincount(wins)[1:2048])[:8] + 1))
# residual vs degree of the pair's ids in training
deg = np.bincount(a, minlength=1026) + np.bincount(b, minlength=1026); dm = np.minimum(deg[a], deg[b]); qs = np.quantile(dm, [0, .2, .4, .6, .8, 1])
print("rmse by min degree quintile:", " ".join("%.3f" % np.sqrt(se[(dm >= lo) & (dm <= hi)].mean()) for lo, hi in zip(qs[:-1], qs[1:])))
