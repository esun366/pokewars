# is noise what makes the hard images hard? degrade clean held-out images to the contrast and noise of the
# noisiest decile and compare the classifier's accuracy with its accuracy on the real noisy decile
import sys, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
from classify_net import make_net, norm
torch.set_num_threads(8)
c = np.load("cache.npz"); lab = c["id1"] >= 0; sp = np.load("split.npz"); hold = sp["hold_img"]
img_id = np.zeros(len(c["imgs"]), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]; true = img_id[hold]
net = make_net(1026, 1.0, 0.2); net.load_state_dict(torch.load("cls_s9_split_c45local.pt", map_location="cpu")); net.eval()
def stats(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); noise = np.abs(im - med).reshape(len(im), -1).mean(1); f = med.reshape(len(im), -1)
    return np.quantile(f, .9, axis=1), np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1), noise
def acc(im, ids):
    out = []
    with torch.no_grad():
        for k in range(0, len(im), 500):
            x = norm(torch.tensor(im[k:k + 500])[:, None]); out.append((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1))
    return (torch.cat(out).numpy() == ids).mean()
im = c["imgs"][hold].astype(np.float32); bg, con, noi = stats(im); snr = con / (noi + 1); q = np.quantile(snr, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(q, snr, side="right") - 1, 0, 9)
rs = np.random.RandomState(0); sub = np.concatenate([rs.choice(np.where(dec == d)[0], 600, replace=False) for d in range(10)])
print("real images, accuracy by contrast/noise decile (600 each, 2 views):", " ".join("%.3f" % acc(im[sub[d * 600:(d + 1) * 600]], true[sub[d * 600:(d + 1) * 600]]) for d in range(10)), flush=True)
# calibrate: how much does the noise measure rise per unit of added gaussian sigma
cl = np.where(dec == 9)[0][:300]; k = (stats(im[cl] + rs.randn(len(cl), 32, 32).astype(np.float32) * 25)[2] ** 2 - noi[cl] ** 2).mean() ** .5 / 25
src = rs.choice(np.where(dec >= 7)[0], 1500, replace=False); tgt = rs.choice(np.where(dec == 0)[0], 1500)
alpha = np.minimum(1, con[tgt] / con[src]); sadd = np.sqrt(np.maximum(0, noi[tgt] ** 2 - (alpha * noi[src]) ** 2)) / k
x = bg[src][:, None, None] + alpha[:, None, None] * (im[src] - bg[src][:, None, None]) + (bg[tgt] - bg[src])[:, None, None] + rs.randn(1500, 32, 32).astype(np.float32) * sadd[:, None, None]
x = np.clip(np.round(x), 0, 255).astype(np.float32); b2, c2, n2 = stats(x)
print("noise-measure gain per unit sigma %.3f | target decile: contrast %.1f noise %.1f | degraded: contrast %.1f noise %.1f" % (k, con[tgt].mean(), noi[tgt].mean(), c2.mean(), n2.mean()))
print("clean source images (deciles 7-9): acc %.4f | same images degraded to decile-0 statistics: acc %.4f | real decile-0 images: acc %.4f" % (acc(im[src], true[src]), acc(x, true[src]), acc(im[np.where(dec == 0)[0]], true[dec == 0])))
