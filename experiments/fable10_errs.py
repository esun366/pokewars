# montage of ensemble errors on held-out images: image | true species masks (art, home) | predicted species masks; plus p(true), p(pred)
import sys, numpy as np
from PIL import Image
S = sys.argv[1]; E = np.load(S + "/ens6.npy"); h = np.load(S + "/hold.npz"); hi, hid = h["hi"], h["hid"]; P = E[hi].astype(np.float32); c = np.load("cache.npz"); imgs = c["imgs"]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; mz = np.load("fable10_masks.npz" if len(sys.argv) < 3 else sys.argv[2])
pr = P.argmax(1); wrong = np.where(pr != hid)[0]; rs = np.random.RandomState(0); pick = rs.choice(wrong, 60, replace=False)
def mk(a, n=3):
    m = mz["mask"][mz["dex0"] == dex[a] - 1][:n]; out = [255 - np.array(Image.fromarray(x).resize((32, 32), Image.BILINEAR)) for x in m]
    while len(out) < n: out.append(np.full((32, 32), 128, np.uint8))
    return out
cells = []
for k in pick:
    cells.append(np.concatenate([np.pad(x, 1, constant_values=128) for x in [imgs[hi[k]]] + mk(hid[k]) + mk(pr[k])], 1)); print("img", hi[k], "true dex", dex[hid[k]], "p %.2f" % P[k, hid[k]], "pred dex", dex[pr[k]], "p %.2f" % P[k, pr[k]])
rows = [np.concatenate([np.pad(c_, ((0, 0), (0, 6)), constant_values=0) for c_ in cells[r * 4:(r + 1) * 4]], 1) for r in range(15)]
im = np.concatenate(rows, 0); Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.NEAREST).save(S + "/errs.png")
