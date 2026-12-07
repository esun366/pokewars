# which knob of the level renderer makes renders harder or easier than real images for a real-trained classifier?
# prints accuracy per level for the base settings and for one-knob overrides of the hard level
# usage: fable10_lvcheck.py [WEIGHTS.pt] ; real reference: held-out accuracy by noise decile
import sys, copy, numpy as np, torch
sys.path.insert(0, "src")
import fable10_render as fr
from classify_net import make_net, norm
dev = "cuda"; W = sys.argv[1] if len(sys.argv) > 1 else "cls_s191_split_locfit2.pt"
net = make_net(1026, 1.5).to(dev); net.load_state_dict(torch.load(W, map_location=dev)); net.eval()
mz = np.load("fable10_masks.npz"); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; tr = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"]) & (mz["source"] < 3)
mk = torch.tensor(mz["mask"][tr], device=dev).float()[:, None] / 255; y = torch.tensor(d2a[mz["dex0"][tr]], device=dev)
def acc(lv, c=fr.LVC, n=6000):
    torch.manual_seed(0); ok = []
    with torch.no_grad():
        for k in range(0, n, 1000):
            xs, j = fr.render_lv(mk, 1000, None, lv, c); x = norm((xs * 255).round()); ok.append(((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1) == y[j]).float().mean().item())
    return 100 * np.mean(ok)
one = lambda i, **kw: [dict(fr.LV[i], p=1.0, **kw)]
print("base masks only (art, home, female). per level: easy %.1f medium %.1f hard %.1f | no occlusion: %.1f %.1f %.1f" % (acc(one(0)), acc(one(1)), acc(one(2)), *[acc(one(i), dict(fr.LVC, occ_p=0.0)) for i in range(3)]), flush=True)
H = fr.LV[2]
for nm, kw in (("rot 57", dict(rot=57)), ("rot 30", dict(rot=30)), ("blur max 0.75", dict(blur=(0.4, 0.75))), ("blur 0.4 fixed", dict(blur=(0.4, 0.41))), ("noise 24-30", dict(noise=(24.0, 30.0))), ("noise 16-24", dict(noise=(16.0, 24.0))), ("contrast 92-150", dict(contrast=(92, 150))),
               ("shift 0.3", dict(shift=0.3)), ("size 0.76-1.0", dict(size=(0.76, 1.0))), ("specks 7-22", dict(specks=(7, 22))), ("rot 57 + blur 0.75", dict(rot=57, blur=(0.4, 0.75))), ("rot 57, blur .75, shift .4, size to 1.15", dict(rot=57, blur=(0.4, 0.75), shift=0.4, size=(0.76, 1.15)))):
    print("hard level with %-40s %.1f" % (nm + ":", acc(one(2, **kw))), flush=True)
