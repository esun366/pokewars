# per dex number: silhouettes from the given source dirs, then its cleanest labeled real images
# usage: fable10_look3.py OUT.png dir1,dir2,... dex dex ...
import sys, os, numpy as np
from PIL import Image
from scipy import ndimage
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]; ids = np.zeros(len(imgs), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
mp = np.load("mapping.npz"); anon = np.zeros(1026, int); anon[mp["dex"]] = mp["anon"]
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
def sil(p):
    if not (os.path.exists(p) and os.path.getsize(p)): return np.full((32, 32), 128, np.uint8)
    a = Image.open(p).convert("RGBA").split()[3]; a = a.crop(a.getbbox()); w, h = a.size; m = max(w, h); sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2)); return 255 - np.array(sq.resize((32, 32), Image.LANCZOS))
rows = []
for dx in sys.argv[3:]:
    li = np.where(ids == anon[int(dx)])[0]; s = snr(imgs[li].astype(np.float32)); pick = li[np.argsort(-s)[:28]]
    rows.append(np.concatenate([np.pad(x, 1, constant_values=128) for x in [sil(f"{d}/{dx}.png") for d in sys.argv[2].split(",")] + list(imgs[pick])], 1))
im = np.concatenate(rows, 0); Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.NEAREST).save(sys.argv[1])
