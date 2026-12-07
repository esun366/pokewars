import numpy as np
from PIL import Image
c = np.load("cache.npz"); imgs, tr1, id1 = c["imgs"], c["tr1"], c["id1"]
print(imgs.shape, imgs.dtype, imgs.mean(), imgs.std())
rows=[]
for pid in (5, 300, 777):
    ix = np.unique(tr1[id1==pid])[:8]
    rows.append(np.concatenate(list(imgs[ix]),1))
Image.fromarray(np.concatenate(rows,0)).resize((8*32*4,3*32*4), Image.NEAREST).save("look.png")
# per-id mean image vs single image: how noisy
ix = np.unique(tr1[id1==5]); m = imgs[ix].astype(float).mean(0)
print("n imgs id5", len(ix), "pixel std around id mean", (imgs[ix]-m).std(), "mean img std", m.std())
