# render-vs-real check: cls_s51_split_r4split.pt accuracy on real held-out images and on renders made with candidate
# settings, by the real contrast/noise deciles. a faithful renderer should give the real numbers.
# usage: fable7_check.py MASKS.npz '{"key": value, ...}' ...   (each dict overrides fable7_render.CFG)
import sys, ast, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import fable7_render as fr
from classify_net import make_net, norm
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
if dev == "cuda": torch.cuda.set_per_process_memory_fraction(0.12)
c = np.load("cache.npz"); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]; ids = np.zeros(len(c["imgs"]), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
net = make_net(1026, 1.5).to(dev); net.load_state_dict(torch.load("cls_s51_split_r4split.pt", map_location=dev)); net.eval()
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
def pred(x255):
    out = []
    with torch.no_grad():
        for k in range(0, len(x255), 250):
            x = norm(torch.tensor(x255[k:k + 250], device=dev)[:, None]); out.append((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1).cpu())
    return torch.cat(out).numpy()
rs = np.random.RandomState(0); hi = rs.choice(len(hold), 5000, replace=False); im = c["imgs"][hold[hi]].astype(np.float32); s = snr(im); q = np.quantile(s, np.linspace(0, 1, 11)); q[0], q[-1] = -1, 1e9
ok = pred(im) == ids[hold[hi]]; d = np.searchsorted(q, s, side="right") - 1; fmt = lambda o, dd: " ".join("%.3f" % o[dd == k].mean() if (dd == k).sum() > 20 else "  -  " for k in range(10))
print("REAL held-out: top-1 %.4f | cleaner half %.4f | by decile, noisiest first: %s" % (ok.mean(), ok[d >= 5].mean(), fmt(ok, d)), flush=True)
mz = np.load(sys.argv[1]); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; tr = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"]) & (mz["source"] < 2 if "masks.npz" == sys.argv[1] else True)
mk = torch.tensor(mz["mask"][tr], device=dev).float()[:, None] / 255; y = d2a[mz["dex0"][tr]]
for spec in sys.argv[2:]:
    xs, j = fr.render(mk, 5000, dict(fr.OLD if "OLD" in spec else fr.CFG, **ast.literal_eval(spec.replace("OLD", "")))); x = (xs[:, 0] * 255).round().cpu().numpy().astype(np.float32); okr = pred(x) == y[j.cpu().numpy()]; dr = np.searchsorted(q, snr(x), side="right") - 1
    print("%s\n   top-1 %.4f | cleaner half %.4f | by decile: %s | share per decile: %s" % (spec, okr.mean(), okr[dr >= 5].mean(), fmt(okr, dr), " ".join("%.2f" % (dr == k).mean() for k in range(10))), flush=True)
