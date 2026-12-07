import numpy as np, sys
from PIL import Image
c = np.load("cache.npz"); lab = c["id1"] >= 0
img_id = -np.ones(len(c["imgs"]), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
out = sys.argv[1]; rows = []
for i in (1, 25, 150, 700):
    idx = np.where(img_id == i)[0][:16]
    rows.append(np.concatenate([np.pad(c["imgs"][j], 1, constant_values=0) for j in idx], 1))
im = np.concatenate(rows, 0); Image.fromarray(im).resize((im.shape[1] * 4, im.shape[0] * 4), Image.NEAREST).save(out)
x = c["imgs"][np.where(img_id == 25)[0][:200]].astype(float)
print("pixel hist of id 25 imgs (bins of 16):", np.histogram(x, bins=16, range=(0, 256))[0])
print("frac exactly 0: %.4f exactly 255: %.4f" % ((x == 0).mean(), (x == 255).mean()))
