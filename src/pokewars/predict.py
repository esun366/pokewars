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

import dataclasses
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


@dataclasses.dataclass(frozen=True)
class ReservationSettings:
    sharp: float = 2.0  # power on the ensemble mean
    k: int = 20  # candidate ids per image
    rounds: int = 3  # reservation rounds
    sigma: float = 1.0  # width of the observed-score fit for unlabeled rows


def reserve_rows(
    runs: list[Path], table: Path, cache: dict, local_test: bool, settings: ReservationSettings
) -> Reservation:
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
    P = load_probs(runs, settings.sharp)
    return soft_reserve(P, rows1, rows2, T, seen, y, settings.sigma, settings.rounds, settings.k)


def evaluate(table: Path, runs: list[Path], cache: dict, settings: ReservationSettings) -> float:
    """local score of split runs with a split table, also on each half of the rows (tune on one,
    confirm on the other: choices made on all of them inflate the score)"""
    res = reserve_rows(runs, table, cache, True, settings)
    lab = cache["id1"] >= 0
    val = np.load(valrows_path(table))
    a, b, y = cache["id1"][lab][val], cache["id2"][lab][val], cache["y"][lab][val]
    pred, pair = res.pred[: len(val)], res.pair[: len(val)]
    score = kaggle_score(rmse(pred, y))
    tune, confirm = (kaggle_score(rmse(pred[h], y[h])) for h in (slice(0, None, 2), slice(1, None, 2)))
    pair_acc = ((pair[:, 0] == a) & (pair[:, 1] == b)).mean()
    log.info(
        f"local score {score:.2f} (tune {tune:.2f}, confirm {confirm:.2f}), pair accuracy {pair_acc:.4f}"
    )
    return score


def submit(table: Path, runs: list[Path], out: Path, cache: dict, settings: ReservationSettings) -> None:
    res = reserve_rows(runs, table, cache, False, settings)
    n_test = len(cache["te1"])
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub["result"] = np.clip(res.pred[:n_test], 0, 10)
    assert len(sub) == n_test == 80000
    sub.to_csv(out, index=False)
    log.info(f"wrote {out}, mean pair confidence {res.confidence[:n_test].mean():.4f}")


def evaluate_command(
    table: Path, runs: list[Path], sharp: float = 2.0, cache: Path = Path("cache.npz")
) -> None:
    """Print the local score of split runs with a split table."""
    evaluate(table, runs, load_cache(cache), ReservationSettings(sharp))


def submit_command(
    table: Path, out: Path, runs: list[Path], sharp: float = 2.0, cache: Path = Path("cache.npz")
) -> None:
    """Write the Kaggle submission from a full-data table and the runs of an ensemble."""
    submit(table, runs, out, load_cache(cache), ReservationSettings(sharp))


def pseudo_pairs_command(
    table: Path,
    out: Path,
    runs: list[Path],
    min_confidence: float = 0.5,
    sharp: float = 2.0,
    cache: Path = Path("cache.npz"),
) -> None:
    """Write the most likely pair (a, b, y, w) of every unlabeled training row, for the matchup fit.

    Keeps a row if its pair has confidence above min_confidence and no other unlabeled row, of any
    confidence, has the same most likely pair (a pair occurs once, so any second claim makes both
    doubtful). The shipped pairs were made this way.
    """
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, False, ReservationSettings(sharp))
    unlabeled = np.where(c["id1"] < 0)[0]
    pair, conf = res.pair[len(c["te1"]) :], res.confidence[len(c["te1"]) :]
    _, inverse, counts = np.unique(pair[:, 0] * N_IDS + pair[:, 1], return_inverse=True, return_counts=True)
    confident = conf > min_confidence
    claimed_once = counts[inverse] == 1  # counted over all unlabeled rows, not only confident ones
    keep = confident & claimed_once
    log.info(f"unlabeled rows {len(unlabeled)}, kept {keep.sum()} pairs")
    np.savez(
        out, rows=unlabeled[keep], a=pair[keep, 0], b=pair[keep, 1], y=c["y"][unlabeled][keep], w=conf[keep]
    )


def labels_command(
    table: Path,
    out: Path,
    runs: list[Path],
    min_prob: float = 0.95,
    sharp: float = 2.0,
    cache: Path = Path("cache.npz"),
) -> None:
    """Write pseudo labels (img, id) from the rows' pair posteriors.

    Keeps test and unlabeled training images whose best id has at least min_prob; an image in
    several rows takes its most confident row.
    """
    c = load_cache(cache)
    res = reserve_rows(runs, table, c, False, ReservationSettings(sharp))
    unlabeled = c["id1"] < 0
    img = np.concatenate([c["te1"], c["tr1"][unlabeled], c["te2"], c["tr2"][unlabeled]])
    prob = np.concatenate([res.first[0], res.second[0]])
    ids = np.concatenate([res.first[1], res.second[1]])
    order = np.argsort(-prob)
    img, prob, ids = img[order], prob[order], ids[order]
    _, first = np.unique(img, return_index=True)
    img, prob, ids = img[first], prob[first], ids[first]
    keep = prob >= min_prob
    np.savez(out, img=img[keep], id=ids[keep])
    log.info(f"labels kept {keep.sum()} of {len(img)} images at {min_prob}")
