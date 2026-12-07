"""Cache the images and make the local test split.

`cache` decodes each unique PNG once into one uint8 array (cache.npz), so training and prediction
never touch the image files again. Rows refer to images by index into that array.

`split` makes a local test set that mimics Kaggle (split.npz): 8,000 labeled rows whose images the
classifiers never train on and whose pairs the matchup model never trains on. Every local number
in EXPERIMENTS.md is on it; local scores run about 1.7 points above Kaggle.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from pokewars.data import DATA_DIR, SPLIT, labeled_images, load_cache

log = logging.getLogger(__name__)


def read_gray(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))


def build_cache(data_dir: Path = DATA_DIR, out: Path = Path("cache.npz")) -> None:
    """Decode every train and test image once into cache.npz."""
    train, test = pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "test.csv")
    columns = [train.noisy_image1, train.noisy_image2, test.noisy_image1, test.noisy_image2]
    codes, paths = pd.factorize(pd.concat(columns))  # image index per row slot, in first-seen order
    tr1, tr2, te1, te2 = np.split(codes, np.cumsum([len(c) for c in columns])[:-1])
    with ThreadPoolExecutor(24) as pool:
        imgs = np.stack(list(pool.map(read_gray, [data_dir / p for p in paths], chunksize=2000)))
    id1, id2 = (train[c].fillna(-1).astype(int).values for c in ("pokemon_id1", "pokemon_id2"))
    y = train.result.values.astype(np.float32)
    np.savez(out, imgs=imgs, tr1=tr1, tr2=tr2, te1=te1, te2=te2, id1=id1, id2=id2, y=y)
    log.info(f"images {imgs.shape}, train rows {len(train)}, test rows {len(test)}")


def make_split(cache: Path = Path("cache.npz"), out: Path = SPLIT, rows: int = 8000) -> None:
    """Hold out labeled rows and all their images as the local test set."""
    c = load_cache(cache)
    lab = np.where(c["id1"] >= 0)[0]
    test_rows = np.sort(np.random.RandomState(42).choice(lab, rows, replace=False))
    hold_img = np.unique(np.concatenate([c["tr1"][test_rows], c["tr2"][test_rows]]))
    log.info(f"test rows {len(test_rows)}, held images {len(hold_img)} of {len(labeled_images(c)[0])}")
    np.savez(out, test_rows=test_rows, hold_img=hold_img)
