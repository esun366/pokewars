# sim-to-real gap by noise level: cls_s51_split_r4split.pt (trained on real + renders) on fresh renders from each source,
# binned by the same contrast/noise deciles as the real held-out images. if renders at the same noise level are much
# easier than real images, the real images contain something the renders lack
import sys, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import sprites; sprites.dev = "cpu"
from classify_net import make_net, norm
torch.set_num_threads(10); torch.manual_seed(0)
c = np.load("cache.npz"); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]; ids = np.zeros(len(c["imgs"]), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
net = make_net(1026, 1.5); net.load_state_dict(torch.load("cls_s51_split_r4split.pt", map_location="cpu")); net.eval()
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
def pred(x255):
    out = []
    with torch.no_grad():
        for k in range(0, len(x255), 500):
            x = norm(torch.tensor(x255[k:k + 500])[:, None]); out.append((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1))
    return torch.cat(out).numpy()
rs = np.random.RandomState(0); hi = rs.choice(len(hold), 5000, replace=False); im = c["imgs"][hold[hi]].astype(np.float32); s = snr(im); q = np.quantile(s, np.linspace(0, 1, 11)); q[0], q[-1] = -1, 1e9
ok = pred(im) == ids[hold[hi]]; d = np.searchsorted(q, s, side="right") - 1
print("real held-out (2 views): top-1 %.4f | by decile, noisiest first: %s" % (ok.mean(), " ".join("%.3f" % ok[d == k].mean() for k in range(10))), flush=True)
mz = np.load("masks.npz"); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; tr = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"])
for nm, sel in [("art", mz["source"] == 0), ("home", mz["source"] == 1), ("front sprites", mz["source"] == 2)]:
    mk = torch.tensor(mz["mask"][sel & tr]).float()[:, None] / 255; y = d2a[mz["dex0"][sel & tr]]; xs, j = sprites.render_silhouettes(mk, 6000); x = (xs[:, 0] * 255).round().numpy().astype(np.float32)
    okr = pred(x) == y[j.numpy()]; dr = np.searchsorted(q, snr(x), side="right") - 1
    print("renders from %-13s top-1 %.4f | by the same deciles: %s | share of renders per decile: %s" % (nm, okr.mean(), " ".join("%.3f" % okr[dr == k].mean() for k in range(10)), " ".join("%.2f" % (dr == k).mean() for k in range(10))), flush=True)
