# exact speck values: spikes in the pooled pixel histogram, then per-image counts of those exact values
import numpy as np
rs = np.random.RandomState(0); c = np.load("cache.npz"); im = c["imgs"][rs.choice(len(c["imgs"]), 30000, replace=False)]
h = np.bincount(im.ravel(), minlength=256).astype(float); sm = np.convolve(h, np.ones(9) / 9, mode="same"); ratio = h / np.maximum(sm, 1)
print("values whose count is over 1.5x their neighbours:", [(int(v), int(h[v]), round(float(ratio[v]), 1)) for v in np.where(ratio > 1.5)[0]])
print("counts at 0..3:", h[:4].astype(int), "at 252..255:", h[252:].astype(int), "at 20..30:", h[20:31].astype(int), "at 225..235:", h[225:236].astype(int))
for v in [int(x) for x in np.where(ratio > 1.5)[0]]:
    base = (h[v - 2] + h[v + 2]) / 2 / len(im) if 2 <= v <= 253 else 0; n = (im == v).reshape(len(im), -1).sum(1)
    print("value %d: per-image count quantiles 5/25/50/75/95/99: %s, mean %.2f (neighbouring values give %.2f by chance); images with <= 1: %.3f" % (v, np.quantile(n, [.05, .25, .5, .75, .95, .99]), n.mean(), base, (n <= 1).mean()))
n25 = (im == 25).reshape(len(im), -1).sum(1); x = im.reshape(len(im), -1).astype(np.float32); 
for v in [int(x_) for x_ in np.where(ratio > 1.5)[0] if x_ != 25]:
    print("corr(count of 25, count of %d) per image: %.3f" % (v, np.corrcoef(n25, (im == v).reshape(len(im), -1).sum(1))[0, 1]))
print("count of 25 per image, histogram 0..30:", np.bincount(np.minimum(n25, 30), minlength=31))
