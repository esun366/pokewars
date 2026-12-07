# renderer fidelity check: a real-trained classifier's accuracy by noise decile on real held-out images and on empirical renders
# usage: fable10_check.py TABLE.npy [occ_p ...]
import sys, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import fable10_render as fr
from classify_net import make_net, norm
dev = "cuda"; torch.manual_seed(0)
c = np.load("cache.npz"); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]; ids = np.zeros(len(c["imgs"]), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
net = make_net(1026, 1.5).to(dev); net.load_state_dict(torch.load("cls_s191_split_locfit2.pt", map_location=dev)); net.eval()
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
def pred(x255):
    out = []
    with torch.no_grad():
        for k in range(0, len(x255), 500):
            x = norm(torch.tensor(x255[k:k + 500], device=dev)[:, None]); out.append((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1).cpu())
    return torch.cat(out).numpy()
im = c["imgs"][hold].astype(np.float32); s = snr(im); q = np.quantile(s, np.linspace(0, 1, 11)); q[0], q[-1] = -1, 1e9
ok = pred(im) == ids[hold]; d = np.searchsorted(q, s, side="right") - 1; fmt = lambda o, dd: " ".join("%.1f" % (100 * o[dd == k].mean()) for k in range(10))
print("REAL held-out: top-1 %.4f | by decile, noisiest first: %s" % (ok.mean(), fmt(ok, d)), flush=True)
mz = np.load("fable10_masks.npz"); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; tr = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"])
mk = torch.tensor(mz["mask"][tr], device=dev).float()[:, None] / 255; y = d2a[mz["dex0"][tr]]; w = torch.tensor(np.load("fable10_maskw.npy"), device=dev)[torch.tensor(tr, device=dev)]; tab = torch.tensor(np.load(sys.argv[1]), device=dev)
for spec in sys.argv[2:] or ['0.4,1.0']:
    occ, ns = [float(v) for v in spec.split(',')]; xs, j = fr.render_emp(mk, 15000, tab, w, occ, noise_scale=ns); x = (xs[:, 0] * 255).round().cpu().numpy().astype(np.float32); okr = pred(x) == y[j.cpu().numpy()]; dr = np.searchsorted(q, snr(x), side="right") - 1
    print("EMP renders noise x%.2f occ_p %.2f: top-1 %.4f | by decile: %s | share per decile: %s" % (ns, occ, okr.mean(), fmt(okr, dr), " ".join("%.2f" % (dr == k).mean() for k in range(10))), flush=True)
