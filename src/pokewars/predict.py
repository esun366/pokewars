import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pokewars.data import (
    DATA_DIR,
    N_IDS,
    SPLIT,
    device,
    kaggle_score,
    load_cache,
    load_probs,
    rmse,
    seen_mask,
)
from pokewars.soft_reserve import Reservation, soft_reserve

log = logging.getLogger(__name__)
MIN_PAIR_CONFIDENCE = 0.5
MIN_LABEL_PROB = 0.95


def reserve_rows(runs: list[Path], table: Path, cache: dict, local_test: bool) -> Reservation:
    dev = device()
    T = torch.tensor(np.load(table), device=dev).float()
    seen = seen_mask(cache, dev)
    unlabeled = cache["id1"] < 0
    # callers slice the result by this order
    groups = [
        (cache["te1"], cache["te2"], np.full(len(cache["te1"]), np.nan, np.float32)),
        (cache["tr1"][unlabeled], cache["tr2"][unlabeled], cache["y"][unlabeled].astype(np.float32)),
    ]
    if local_test:
        rows = np.load(SPLIT)["test_rows"]
        seen[cache["id1"][rows], cache["id2"][rows]] = False
        groups.insert(0, (cache["tr1"][rows], cache["tr2"][rows], np.full(len(rows), np.nan, np.float32)))
    rows1, rows2, y = (np.concatenate(column) for column in zip(*groups, strict=True))
    return soft_reserve(load_probs(runs), rows1, rows2, T, seen, y)


def evaluate_command(table: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Print the local score of split runs with a split table."""
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=True)
    rows = np.load(SPLIT)["test_rows"]
    a, b, y = c["id1"][rows], c["id2"][rows], c["y"][rows]
    pred, pair = res.pred[: len(rows)], res.pair[: len(rows)]
    score = kaggle_score(rmse(pred, y))
    tune = kaggle_score(rmse(pred[0::2], y[0::2]))
    confirm = kaggle_score(rmse(pred[1::2], y[1::2]))
    pair_acc = ((pair[:, 0] == a) & (pair[:, 1] == b)).mean()
    log.info(
        f"local score {score:.2f} (tune {tune:.2f}, confirm {confirm:.2f}), pair accuracy {pair_acc:.4f}"
    )


def submit_command(table: Path, out: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Write the Kaggle submission."""
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=False)
    n_test = len(c["te1"])
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub["result"] = np.clip(res.pred[:n_test], 0, 10)
    sub.to_csv(out, index=False)
    log.info(f"wrote {out}, mean pair confidence {res.confidence[:n_test].mean():.4f}")


def pseudo_pairs_command(table: Path, out: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Write each confident pair claimed by only one unlabeled training row."""
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=False)
    unlabeled = np.where(c["id1"] < 0)[0]
    pair, conf = res.pair[len(c["te1"]) :], res.confidence[len(c["te1"]) :]
    _, inverse, counts = np.unique(pair[:, 0] * N_IDS + pair[:, 1], return_inverse=True, return_counts=True)
    confident = conf > MIN_PAIR_CONFIDENCE
    claimed_once = counts[inverse] == 1
    keep = confident & claimed_once
    log.info(f"unlabeled rows {len(unlabeled)}, kept {keep.sum()} pairs")
    y = c["y"][unlabeled][keep]
    np.savez(out, rows=unlabeled[keep], a=pair[keep, 0], b=pair[keep, 1], y=y, w=conf[keep])


def labels_command(table: Path, out: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Write confident pseudo labels for the test and unlabeled images."""
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=False)
    unlabeled = c["id1"] < 0
    img = np.concatenate([c["te1"], c["tr1"][unlabeled], c["te2"], c["tr2"][unlabeled]])
    prob = np.concatenate([res.prob_and_id1[0], res.prob_and_id2[0]])
    ids = np.concatenate([res.prob_and_id1[1], res.prob_and_id2[1]])
    order = np.argsort(-prob)
    img, prob, ids = img[order], prob[order], ids[order]
    _, first = np.unique(img, return_index=True)
    img, prob, ids = img[first], prob[first], ids[first]
    keep = prob >= MIN_LABEL_PROB
    np.savez(out, img=img[keep], id=ids[keep])
    log.info(f"labels kept {keep.sum()} of {len(img)} images")
