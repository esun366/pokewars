import numpy as np
import torch

from pokewars import matchup
from pokewars.data import N_IDS, valrows_path
from pokewars.matchup import MatchupNet, pair_features, standardize, win_table


def test_split_valrows_index_the_labeled_rows(tmp_path, monkeypatch):
    # rows 0, 2, 5 are unlabeled; the local test rows are rows 3 and 6 of the full train table
    id1 = np.array([-1, 10, -1, 11, 12, -1, 13, 14])
    np.savez(tmp_path / "cache.npz", id1=id1, id2=id1 + 100, y=np.arange(8.0))
    np.savez(tmp_path / "split.npz", test_rows=np.array([3, 6]))
    monkeypatch.setattr(matchup, "SPLIT", tmp_path / "split.npz")
    monkeypatch.setattr(matchup, "dex_of_anon", lambda mapping: None)
    monkeypatch.setattr(matchup, "build_features", lambda dex: (None, None))
    fitted = {}

    def fake_fit(id_features, pair_features, pairs, pseudo, cfg):
        fitted.update(pairs)
        return np.zeros((200, 200))

    monkeypatch.setattr(matchup, "fit_table", fake_fit)
    out = tmp_path / "table_split.npy"
    matchup.matchup_command("split", out, cache=tmp_path / "cache.npz")
    val = np.load(valrows_path(out))
    lab = id1 >= 0
    assert list(id1[lab][val]) == [11, 13]  # how predict.reserve_rows reads them back
    assert list(fitted["a"]) == [10, 12, 14]


def toy_net(n_pair: int = 3) -> tuple[MatchupNet, torch.Tensor]:
    torch.manual_seed(0)
    net = MatchupNet(torch.randn(N_IDS, 5), n_pair, hidden=16)
    with torch.no_grad():  # give the latent terms nonzero values
        net.s.normal_()
        net.free.normal_()
    return net, torch.randn(N_IDS, N_IDS, n_pair)


def test_logit_is_antisymmetric():
    net, pairs = toy_net()
    a, b = torch.randint(1, N_IDS, (50,)), torch.randint(1, N_IDS, (50,))
    with torch.no_grad():
        torch.testing.assert_close(net(a, b, pairs), -net(b, a, pairs), atol=1e-5, rtol=0)


def test_win_table_is_complementary_with_half_on_the_diagonal():
    net, pairs = toy_net()
    T = win_table(net, pairs)[1:, 1:]
    torch.testing.assert_close(T + T.T, torch.ones_like(T), atol=1e-5, rtol=0)
    torch.testing.assert_close(T.diagonal(), torch.full((N_IDS - 1,), 0.5), atol=1e-5, rtol=0)


def test_pair_features_are_finite():
    rng = np.random.default_rng(0)
    types = rng.integers(0, 19, (N_IDS, 2))
    types[:, 0] = np.maximum(types[:, 0], 1)  # every species has a first type
    stats = rng.integers(20, 200, (N_IDS, 6)).astype(np.float64)
    chart = rng.choice([0.0, 0.5, 1.0, 2.0], (19, 19)).astype(np.float32)
    prof, prio = (rng.random((2, N_IDS, 19, 2)) * 100 for _ in range(2))
    features = standardize(pair_features(types, stats, chart, prof, prio))
    assert features.shape == (N_IDS, N_IDS, 19) and np.isfinite(features).all()
