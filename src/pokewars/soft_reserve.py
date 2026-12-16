import logging
from typing import NamedTuple

import numpy as np
import torch

from pokewars.data import N_IDS

log = logging.getLogger(__name__)


def topk(P: np.ndarray, k: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    values, columns = torch.tensor(P[:, 1:].astype(np.float32)).topk(k, 1)
    return values, columns + 1


class Reservation(NamedTuple):
    pred: np.ndarray
    pair: np.ndarray
    confidence: np.ndarray
    prob_and_id1: tuple[np.ndarray, np.ndarray]
    prob_and_id2: tuple[np.ndarray, np.ndarray]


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
    c = candidate_pairs(P, rows1, rows2, k, T.device)
    scores = T.flatten()[c.key]
    # in this dataset the first id is always smaller and no pair repeats
    prior = c.joint * (c.key // N_IDS < c.key % N_IDS) * ~seen.flatten()[c.key]
    if y is not None:
        prior = prior * score_fit(scores, torch.as_tensor(y, dtype=torch.float32, device=T.device), sigma)
    log.info(f"rows with no usable candidate pair, kept unconstrained: {int(_no_candidate(prior).sum())}")
    w = _normalize(prior, c.joint)
    for _ in range(rounds):
        w = _normalize(prior * chance_others_free(w, c.key), c.joint)
    return summarize(w, c, scores)


class Candidates(NamedTuple):
    joint: torch.Tensor
    key: torch.Tensor
    ids1: torch.Tensor
    ids2: torch.Tensor


def candidate_pairs(P: np.ndarray, rows1, rows2, k: int, dev) -> Candidates:
    v, i = (t.to(dev) for t in topk(P, k))
    r1, r2 = torch.as_tensor(rows1, device=dev), torch.as_tensor(rows2, device=dev)
    joint = v[r1][:, :, None] * v[r2][:, None, :]
    key = i[r1][:, :, None] * N_IDS + i[r2][:, None, :]
    return Candidates(joint, key, i[r1], i[r2])


def score_fit(scores: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
    observed = y[:, None, None]
    fit = torch.exp(-((scores - torch.nan_to_num(observed)) ** 2) / (2 * sigma**2))
    return torch.where(torch.isnan(observed), torch.ones_like(scores), fit)


def _no_candidate(w: torch.Tensor) -> torch.Tensor:
    return w.sum((1, 2), keepdim=True) <= 1e-12


def _normalize(w: torch.Tensor, joint: torch.Tensor) -> torch.Tensor:
    unconstrained = joint / joint.sum((1, 2), keepdim=True)
    return torch.where(_no_candidate(w), unconstrained, w / w.sum((1, 2), keepdim=True).clamp(min=1e-30))


def chance_others_free(w: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    log_free = torch.log1p(-w.clamp(max=1 - 1e-4))
    all_rows = torch.zeros(N_IDS * N_IDS, device=w.device)
    all_rows.index_put_((key.flatten(),), log_free.flatten(), accumulate=True)
    return torch.exp(all_rows[key] - log_free)


def summarize(w: torch.Tensor, c: Candidates, scores: torch.Tensor) -> Reservation:
    confidence, best = w.flatten(1).max(1)
    best_key = c.key.flatten(1).gather(1, best[:, None])[:, 0]
    p1, j1 = w.sum(2).max(1)
    p2, j2 = w.sum(1).max(1)
    return Reservation(
        pred=(w * scores).sum((1, 2)).cpu().numpy(),
        pair=torch.stack([best_key // N_IDS, best_key % N_IDS], 1).cpu().numpy(),
        confidence=confidence.cpu().numpy(),
        prob_and_id1=(p1.cpu().numpy(), c.ids1.gather(1, j1[:, None])[:, 0].cpu().numpy()),
        prob_and_id2=(p2.cpu().numpy(), c.ids2.gather(1, j2[:, None])[:, 0].cpu().numpy()),
    )
