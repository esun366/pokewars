"""Soft pair reservation: the expected score of every row, with rows competing for pairs.

Why: each ordered pair occurs at most once across train and test, so a pair that one row holds
with high confidence is unlikely to be held by any other row. Each row's weight on a pair is
multiplied by the chance that no other row owns it, prod over other rows of (1 - p_other(pair)),
iterated for a few rounds. Cross-row reservation took the local score from 74.3 to 77.6, and this
soft version beats the hard one (claim a pair above 0.97 confidence) by 0.3 (EXPERIMENTS.md).
Unlabeled training rows take part with their observed score, which sharpens their own pair.

Every row's pairs follow the dataset's rules: first id < second id, and no pair of a labeled
training row (each pair occurs once across train and test).
"""

import logging
from typing import NamedTuple

import numpy as np
import torch

from pokewars.data import N_IDS

log = logging.getLogger(__name__)


def topk(P: np.ndarray, k: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """each image's k most likely ids (1..1025) and their probs"""
    values, columns = torch.tensor(P[:, 1:].astype(np.float32)).topk(k, 1)  # column 0 is unused
    return values, columns + 1


class Reservation(NamedTuple):
    pred: np.ndarray  # (n,) expected score per row
    pair: np.ndarray  # (n, 2) most likely pair per row
    confidence: np.ndarray  # (n,) weight of that pair
    first: tuple[np.ndarray, np.ndarray]  # (prob, id) of the best id of each row's first image
    second: tuple[np.ndarray, np.ndarray]  # the same for the second image


def soft_reserve(
    P: np.ndarray,
    rows1: np.ndarray,
    rows2: np.ndarray,
    T: torch.Tensor,
    seen: torch.Tensor,
    y: np.ndarray | None = None,
    sigma: float = 1.0,
    rounds: int = 3,
    k: int = 20,
) -> Reservation:
    """P: sharpened probs of every image; rows1, rows2: image index per row for every row that
    competes for pairs (local test rows, test rows, unlabeled training rows); T: score table on the
    compute device; seen: pairs of labeled training rows; y: observed score per row, nan if unknown.
    Rows with no usable candidate keep their unconstrained weights (see _normalize)."""
    c = candidate_pairs(P, rows1, rows2, k, T.device)
    scores = T.flatten()[c.key]
    prior = c.joint * (c.key // N_IDS < c.key % N_IDS) * ~seen.flatten()[c.key]
    if y is not None:
        prior = prior * score_fit(scores, torch.as_tensor(y, dtype=torch.float32, device=T.device), sigma)
    log.info(f"rows with no usable candidate pair, kept unconstrained: {int(_no_candidate(prior).sum())}")
    w = _normalize(prior, c.joint)
    for _ in range(rounds):
        w = _normalize(prior * chance_others_free(w, c.key), c.joint)
    return summarize(w, c, scores)


class Candidates(NamedTuple):
    joint: torch.Tensor  # (n, k, k) product of the two images' probs
    key: torch.Tensor  # (n, k, k) flat pair index a * N_IDS + b
    ids1: torch.Tensor  # (n, k) candidate ids of each row's first image
    ids2: torch.Tensor


def candidate_pairs(P: np.ndarray, rows1, rows2, k: int, dev) -> Candidates:
    """every pair of the two images' top-k ids, for each row"""
    v, i = (t.to(dev) for t in topk(P, k))
    r1, r2 = torch.as_tensor(rows1, device=dev), torch.as_tensor(rows2, device=dev)
    joint = v[r1][:, :, None] * v[r2][:, None, :]
    key = i[r1][:, :, None] * N_IDS + i[r2][:, None, :]
    return Candidates(joint, key, i[r1], i[r2])


def score_fit(scores: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
    """gaussian fit of each row's observed score to each candidate's table score; 1 where y is nan"""
    observed = y[:, None, None]
    fit = torch.exp(-((scores - torch.nan_to_num(observed)) ** 2) / (2 * sigma**2))
    return torch.where(torch.isnan(observed), torch.ones_like(scores), fit)


def _no_candidate(w: torch.Tensor) -> torch.Tensor:
    """(n, 1, 1) rows whose weights are all (near) zero"""
    return w.sum((1, 2), keepdim=True) <= 1e-12


def _normalize(w: torch.Tensor, joint: torch.Tensor) -> torch.Tensor:
    """weights summing to 1 per row. A row with no usable candidate (all 20 x 20 candidate pairs
    break a < b or are labeled pairs, or none fits its observed score) keeps its unconstrained
    `joint` weights, so it still gets an expected score instead of nothing; such rows are rare, and
    the submitted scores were made this way"""
    unconstrained = joint / joint.sum((1, 2), keepdim=True)
    return torch.where(_no_candidate(w), unconstrained, w / w.sum((1, 2), keepdim=True).clamp(min=1e-30))


def chance_others_free(w: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """for each row and candidate pair, the chance that no other row owns that pair"""
    log_free = torch.log1p(-w.clamp(max=1 - 1e-4))  # log chance this row does not own the pair
    all_rows = torch.zeros(N_IDS * N_IDS, device=w.device)
    all_rows.index_put_((key.flatten(),), log_free.flatten(), accumulate=True)
    return torch.exp(all_rows[key] - log_free)  # this row's own term taken out


def summarize(w: torch.Tensor, c: Candidates, scores: torch.Tensor) -> Reservation:
    confidence, best = w.flatten(1).max(1)
    best_key = c.key.flatten(1).gather(1, best[:, None])[:, 0]
    p1, j1 = w.sum(2).max(1)
    p2, j2 = w.sum(1).max(1)
    return Reservation(
        pred=(w * scores).sum((1, 2)).cpu().numpy(),
        pair=torch.stack([best_key // N_IDS, best_key % N_IDS], 1).cpu().numpy(),
        confidence=confidence.cpu().numpy(),
        first=(p1.cpu().numpy(), c.ids1.gather(1, j1[:, None])[:, 0].cpu().numpy()),
        second=(p2.cpu().numpy(), c.ids2.gather(1, j2[:, None])[:, 0].cpu().numpy()),
    )
