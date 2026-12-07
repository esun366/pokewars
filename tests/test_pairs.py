import numpy as np
import torch

from pokewars.data import N_IDS
from pokewars.soft_reserve import soft_reserve, topk

NO_SEEN = torch.zeros(N_IDS, N_IDS, dtype=torch.bool)


def probs(rows):
    """probs (n_images, N_IDS) from {id: prob} per image; leftover mass on ids no row uses"""
    P = np.zeros((len(rows), N_IDS), np.float32)
    for k, row in enumerate(rows):
        for i, p in row.items():
            P[k, i] = p
        P[k, 1000:] = (1 - P[k].sum()) / (N_IDS - 1000)
    return P


def table(**scores):
    """score table, 5 everywhere except the given pairs ("a_b": score)"""
    T = torch.full((N_IDS, N_IDS), 5.0)
    for pair, score in scores.items():
        a, b = map(int, pair.strip("p").split("_"))
        T[a, b] = score
    return T


def test_topk_skips_column_zero():
    v, i = topk(probs([{5: 0.9}]), k=3)
    assert i[0, 0] == 5 and (i > 0).all()


def test_pairs_follow_the_rules():
    # candidates (3, 5) seen, (7, 5) breaks a < b: (3, 8) and (7, 8) share the weight
    seen = NO_SEEN.clone()
    seen[3, 5] = True
    T = table(p3_5=0.0, p7_5=0.0, p3_8=9.0, p7_8=3.0)
    res = soft_reserve(probs([{3: 0.5, 7: 0.5}, {5: 0.5, 8: 0.5}]), [0], [1], T, seen, k=2)
    assert tuple(res.pair[0]) in {(3, 8), (7, 8)}
    np.testing.assert_allclose(res.pred, [6.0], atol=1e-4)  # mean of 9 and 3


def test_a_claimed_pair_is_down_weighted_for_other_rows():
    # row 0 is sure of (1, 2); row 1 is torn between (1, 2) and (3, 4)
    P = probs([{1: 0.99}, {2: 0.99}, {1: 0.5, 3: 0.5}, {2: 0.5, 4: 0.5}])
    T = table(p1_2=9.0, p3_4=1.0)
    alone = soft_reserve(P, [2], [3], T, NO_SEEN)
    together = soft_reserve(P, [0, 2], [1, 3], T, NO_SEEN)
    assert tuple(together.pair[0]) == (1, 2) and tuple(together.pair[1]) == (3, 4)
    assert together.pred[1] < alone.pred[0]


def test_observed_scores_pick_the_pair():
    res = soft_reserve(
        probs([{1: 0.5, 3: 0.5}, {2: 0.5, 4: 0.5}]), [0], [1], table(p1_2=9.0, p3_4=1.0), NO_SEEN, [1.0]
    )
    assert tuple(res.pair[0]) == (3, 4)


def test_a_row_without_a_legal_pair_keeps_its_unconstrained_weights(caplog):
    # both candidates break a < b: (9, 2) and (9, 4); the row still gets their mean score
    P = probs([{9: 1.0}, {2: 0.5, 4: 0.5}])
    with caplog.at_level("INFO"):
        res = soft_reserve(P, [0], [1], table(p9_2=8.0, p9_4=2.0), NO_SEEN, k=2)
    np.testing.assert_allclose(res.pred, [5.0], atol=1e-4)
    assert "kept unconstrained: 1" in caplog.text
