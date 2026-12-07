"""Soft pair reservation over every row of an ensemble -> local score, pseudo labels, pseudo
pairs or the submission.

An ensemble is the equal-weight mean of its runs' probs, sharpened by power 2 (data.load_probs).
Rows compete for pairs in soft_reserve.py.

- `evaluate`: local score on the split table's held-out rows (their pairs are left out of the
  seen mask, as the table never trained on them).
- `labels`: pseudo labels for test and unlabeled training images from their row's pair
  posterior (round 6 on; a row's other image and the pair rules sharpen an image's label).
- `pseudo-pairs`: the most likely pair of each unlabeled training row, extra training data for
  the matchup model (its RMSE with true ids went from 0.52 to 0.46 with them, EXPERIMENTS.md).
- `submit`: the Kaggle file, from the split and full-data runs together.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pokewars.data import (
    DATA_DIR,
    N_IDS,
    device,
    kaggle_score,
    load_cache,
    load_probs,
    rmse,
    seen_mask,
    valrows_path,
)
from pokewars.soft_reserve import Reservation, soft_reserve

log = logging.getLogger(__name__)
MIN_PAIR_CONFIDENCE = 0.5  # pseudo pairs
MIN_LABEL_PROB = 0.95  # pseudo labels


def reserve_rows(runs: list[Path], table: Path, cache: dict, local_test: bool) -> Reservation:
    """soft reservation over test rows and unlabeled training rows (with their observed scores),
    preceded by the table's held-out labeled rows when `local_test`"""
    dev = device()
    T = torch.tensor(np.load(table), device=dev).float()
    seen = seen_mask(cache, dev)
    unlabeled = cache["id1"] < 0
    # (first images, second images, observed scores) per group of rows, in output order
    groups = [
        (cache["te1"], cache["te2"], np.full(len(cache["te1"]), np.nan, np.float32)),
        (cache["tr1"][unlabeled], cache["tr2"][unlabeled], cache["y"][unlabeled].astype(np.float32)),
    ]
    if local_test:
        lab = ~unlabeled
        val = np.load(valrows_path(table))
        seen[cache["id1"][lab][val], cache["id2"][lab][val]] = False
        groups.insert(
            0, (cache["tr1"][lab][val], cache["tr2"][lab][val], np.full(len(val), np.nan, np.float32))
        )
    rows1, rows2, y = (np.concatenate(column) for column in zip(*groups, strict=True))
    return soft_reserve(load_probs(runs), rows1, rows2, T, seen, y)


def evaluate_command(table: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Print the local score of split runs with a split table.

    Also on each half of the rows: tune on one, confirm on the other, since choices made on all of
    them inflate the score.
    """
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=True)
    lab = c["id1"] >= 0
    val = np.load(valrows_path(table))
    a, b, y = c["id1"][lab][val], c["id2"][lab][val], c["y"][lab][val]
    pred, pair = res.pred[: len(val)], res.pair[: len(val)]
    score = kaggle_score(rmse(pred, y))
    tune = kaggle_score(rmse(pred[0::2], y[0::2]))
    confirm = kaggle_score(rmse(pred[1::2], y[1::2]))
    pair_acc = ((pair[:, 0] == a) & (pair[:, 1] == b)).mean()
    log.info(
        f"local score {score:.2f} (tune {tune:.2f}, confirm {confirm:.2f}), pair accuracy {pair_acc:.4f}"
    )


def submit_command(table: Path, out: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Write the Kaggle submission from a full-data table and the runs of an ensemble."""
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=False)
    n_test = len(c["te1"])
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub["result"] = np.clip(res.pred[:n_test], 0, 10)
    sub.to_csv(out, index=False)
    log.info(f"wrote {out}, mean pair confidence {res.confidence[:n_test].mean():.4f}")


def pseudo_pairs_command(table: Path, out: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Write the most likely pair (a, b, y, w) of every unlabeled training row, for the matchup fit.

    Keeps a row if its pair has confidence above MIN_PAIR_CONFIDENCE and no other unlabeled row, of
    any confidence, has the same most likely pair (a pair occurs once, so any second claim makes
    both doubtful). The shipped pairs were made this way.
    """
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=False)
    unlabeled = np.where(c["id1"] < 0)[0]
    pair, conf = res.pair[len(c["te1"]) :], res.confidence[len(c["te1"]) :]
    _, inverse, counts = np.unique(pair[:, 0] * N_IDS + pair[:, 1], return_inverse=True, return_counts=True)
    confident = conf > MIN_PAIR_CONFIDENCE
    claimed_once = counts[inverse] == 1  # counted over all unlabeled rows, not only confident ones
    keep = confident & claimed_once
    log.info(f"unlabeled rows {len(unlabeled)}, kept {keep.sum()} pairs")
    y = c["y"][unlabeled][keep]
    np.savez(out, rows=unlabeled[keep], a=pair[keep, 0], b=pair[keep, 1], y=y, w=conf[keep])


def labels_command(table: Path, out: Path, runs: list[Path], cache: Path = Path("cache.npz")) -> None:
    """Write pseudo labels (img, id) from the rows' pair posteriors.

    Keeps test and unlabeled training images whose best id has at least MIN_LABEL_PROB; an image in
    several rows takes its most confident row.
    """
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, local_test=False)
    unlabeled = c["id1"] < 0
    img = np.concatenate([c["te1"], c["tr1"][unlabeled], c["te2"], c["tr2"][unlabeled]])
    prob = np.concatenate([res.first[0], res.second[0]])
    ids = np.concatenate([res.first[1], res.second[1]])
    order = np.argsort(-prob)
    img, prob, ids = img[order], prob[order], ids[order]
    _, first = np.unique(img, return_index=True)
    img, prob, ids = img[first], prob[first], ids[first]
    keep = prob >= MIN_LABEL_PROB
    np.savez(out, img=img[keep], id=ids[keep])
    log.info(f"labels kept {keep.sum()} of {len(img)} images")
