# loads every unique png once into uint8 arrays, saved as cache.npz
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
D = "/home/eric/dev/kaggle/data/"
tr = pd.read_csv(D + "train.csv"); te = pd.read_csv(D + "test.csv")
paths = pd.unique(pd.concat([tr.noisy_image1, tr.noisy_image2, te.noisy_image1, te.noisy_image2]))
idx = {p: i for i, p in enumerate(paths)}
with ThreadPoolExecutor(24) as ex:
    imgs = np.stack(list(ex.map(lambda p: np.array(Image.open(D + p).convert("L")), paths, chunksize=2000)))
np.savez("/home/eric/dev/kaggle/cache.npz", imgs=imgs,
         tr1=tr.noisy_image1.map(idx).values, tr2=tr.noisy_image2.map(idx).values,
         te1=te.noisy_image1.map(idx).values, te2=te.noisy_image2.map(idx).values,
         id1=tr.pokemon_id1.fillna(-1).astype(int).values, id2=tr.pokemon_id2.fillna(-1).astype(int).values,
         y=tr.result.values.astype(np.float32))
print(imgs.shape, len(tr), len(te))
