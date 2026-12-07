# montage: per species row, its masks (masks2.npz) then its cleanest labeled real images
import sys, numpy as np
from PIL import Image
from scipy import ndimage
S = sys.argv[1]; rs = np.random.RandomState(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
for f in ["masks2.npz", "mapping.npz", "trust.npz", "split.npz", "cache.npz"]:
    z = np.load(f); print(f, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]; ids = np.zeros(len(imgs), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; mz = np.load("masks2.npz"); print("sources", np.bincount(mz["source"]))
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
rows = []
for a in rs.choice(np.arange(1, 1026), 12, replace=False):
    li = np.where(ids == a)[0]; s = snr(imgs[li].astype(np.float32)); pick = li[np.argsort(-s)[:16]]
    mk = mz["mask"][mz["dex0"] == dex[a] - 1][:4]; mk = [255 - np.array(Image.fromarray(m).resize((32, 32), Image.BILINEAR)) for m in mk]
    while len(mk) < 4: mk.append(np.full((32, 32), 128, np.uint8))
    rows.append(np.concatenate([np.pad(x, 1, constant_values=128) for x in mk + list(imgs[pick])], 1)); print("anon", a, "dex", dex[a], "n", len(li))
im = np.concatenate(rows, 0); Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST).save(S + "/look_a.png")
