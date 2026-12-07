# structure checks on ids, pairs and image reuse (no classifier needed)
import numpy as np
c = np.load("cache.npz"); id1, id2, y, tr1, tr2, te1, te2 = (c[k] for k in ["id1","id2","y","tr1","tr2","te1","te2"])
lab = id1 >= 0; a, b, yy = id1[lab], id2[lab], y[lab]
print("rows", len(id1), "labeled", lab.sum())
# image -> id for labeled
img_id = -np.ones(len(c["imgs"]), int); img_id[tr1[lab]] = a; 
conflict = (img_id[tr2[lab]] != -1) & (img_id[tr2[lab]] != b); print("images with two ids via pos2:", conflict.sum())
img_id[tr2[lab]] = b
n_img = np.bincount(img_id[img_id > 0], minlength=1026)[1:]
print("labeled images per id: mean %.1f std %.2f min %d max %d (poisson std %.2f)" % (n_img.mean(), n_img.std(), n_img.min(), n_img.max(), np.sqrt(n_img.mean())))
# image use counts
allidx = np.concatenate([tr1, tr2]); cnt = np.bincount(allidx, minlength=len(c["imgs"]))
print("train image use count hist", np.bincount(cnt)[:12])
tcnt = np.bincount(np.concatenate([te1, te2]), minlength=len(c["imgs"])); print("test image use hist", np.bincount(tcnt))
# does an image appear in both positions?
s1, s2 = set(tr1.tolist()), set(tr2.tolist()); print("train imgs pos1 only/pos2 only/both", len(s1 - s2), len(s2 - s1), len(s1 & s2))
print("index ranges: tr1 %d-%d tr2 %d-%d te1 %d-%d te2 %d-%d" % (tr1.min(), tr1.max(), tr2.min(), tr2.max(), te1.min(), te1.max(), te2.min(), te2.max()))
# labeled vs unlabeled image index ranges
u = ~lab; ui = np.unique(np.concatenate([tr1[u], tr2[u]])); li = np.unique(np.concatenate([tr1[lab], tr2[lab]]))
print("labeled imgs", len(li), "unlabeled imgs", len(ui), "overlap", len(np.intersect1d(ui, li)))
print("labeled img idx quantiles", np.quantile(li, [0, .25, .5, .75, 1]), "unl", np.quantile(ui, [0, .25, .5, .75, 1]))
# row-level counts per id per position
c1 = np.bincount(a, minlength=1026)[1:]; c2 = np.bincount(b, minlength=1026)[1:]
ids = np.arange(1, 1026)
print("rows as id1: corr with (1025-id)", np.corrcoef(c1, 1025 - ids)[0, 1], " rows as id2 corr with (id-1)", np.corrcoef(c2, ids - 1)[0, 1])
deg = c1 + c2; print("degree per id mean %.1f std %.2f min %d max %d; binomial std %.2f" % (deg.mean(), deg.std(), deg.min(), deg.max(), np.sqrt(deg.mean() * (1 - 184800 / 524800))))
# fraction observed as function of |a-b| and of position
d = b - a; h = np.bincount(d // 103, minlength=10)[:10]; tot = np.array([sum(1025 - k for k in range(max(1, j * 103), min(1025, (j + 1) * 103))) for j in range(10)])
print("observed frac by |a-b| decile", np.round(h / tot, 4))
# is the labeled pair set a uniform sample? per-id image->row: for a given image, how many rows; do rows of same image share partner structure
# images per id as pos1 vs pos2
i1 = np.unique(tr1[lab]); i2 = np.unique(tr2[lab])
p1 = np.bincount(img_id[i1], minlength=1026)[1:]; p2 = np.bincount(img_id[i2], minlength=1026)[1:]
print("imgs per id in pos1: corr with 1025-id %.3f ; pos2 corr with id-1 %.3f" % (np.corrcoef(p1, 1025 - ids)[0, 1], np.corrcoef(p2, ids - 1)[0, 1]))
print("imgs per id total first/last ids", n_img[:5], n_img[-5:], " p1 first/last", p1[:5], p1[-5:], "p2", p2[:5], p2[-5:])
# rows per image by id
print("mean rows/img for labeled imgs", cnt[li].mean(), "unl", cnt[ui].mean())
# row order: neighbor same id rate
print("adjacent labeled rows share id1: %.4f id2: %.4f" % ((a[1:] == a[:-1]).mean(), (b[1:] == b[:-1]).mean()))
# image index vs id
print("corr(img idx, id) labeled", np.corrcoef(li, img_id[li])[0, 1]); 
srt = img_id[li]; print("adjacent image indices same id rate", (srt[1:] == srt[:-1]).mean(), "vs", 1 / 1025)
# y stats: symmetric? score vs position
print("mean y", yy.mean(), "frac 0", (yy == 0).mean(), "frac 10", (yy == 10).mean())
w = np.round(yy * 204.8).astype(int); print("max |y*204.8 - int|", np.abs(yy * 204.8 - w).max(), "odd frac", (w % 2).mean())
# unlabeled rows: y distribution similar?
print("unl mean y", y[u].mean(), "frac0", (y[u] == 0).mean(), "frac10", (y[u] == 10).mean())
# test image idx
ti = np.concatenate([te1, te2]); print("test idx quantiles", np.quantile(ti, [0, .25, .5, .75, 1]))
# image-level stats vs id-level: dark area
imgs = c["imgs"]; dark = (imgs < 100).reshape(len(imgs), -1).mean(1)
print("dark frac quantiles train-lab", np.quantile(dark[li], [.01, .25, .5, .75, .99]), "test", np.quantile(dark[np.unique(ti)], [.01, .25, .5, .75, .99]), "unl", np.quantile(dark[ui], [.01, .25, .5, .75, .99]))
print("mean pix lab %.2f unl %.2f test %.2f" % (imgs[li[:20000]].mean(), imgs[ui[:20000]].mean(), imgs[np.unique(ti)[:20000]].mean()))
