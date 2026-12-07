"""The matchup model: a score table T[a, b] for every pair of anonymous ids.

Why: test rows hold pairs never seen in training, so their scores must be predicted from what
is known about each Pokemon. Through the id -> Pokedex map (mapping.py) the model sees real
types, base stats, movesets and abilities; a per-id strength model alone is useless (RMSE 3.6)
and this one reaches RMSE 0.22 with true ids (EXPERIMENTS.md). It was found by a hillclimb
search (hc/problems/matchup).

logit(a, b) = g(a, b) - g(b, a) + s_a - s_b + U_a.V_b - U_b.V_a, antisymmetric by construction.
g = MLP([h_a, h_b, P_ab, P_ba]); h = encoder(per-Pokemon features: stats, types, learnset
type/power profile, abilities) + a free per-id embedding. P = directional pair features from a
level-50 damage model (best move per class with same-type bonus, type effectiveness and
accuracy, fraction of HP per hit, priority hits, speed order). Weighted binary cross-entropy on
y/10, pseudo pairs (`pokewars pseudo-pairs`) weighted by w * pseudo_weight; mean of seeds.

`pokewars matchup split` fits on labeled rows outside the local test split (T_split_hc.npy, for
`evaluate`); `pokewars matchup full` fits on all labeled rows (T_full_hc.npy, for `submit`).
"""

import dataclasses
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from pokewars.data import EXT_DIR, MAPPING, N_IDS, SPLIT, device, load_cache, rmse, valrows_path

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class MatchupConfig:
    """the hillclimb's best settings"""

    hidden: int = 1024
    epochs: int = 100
    seeds: int = 3
    emb_l2: float = 1e-4  # l2 on the free embeddings and latent factors of the ids in a batch
    pseudo_weight: float = 0.5
    lr: float = 2e-3
    dropout: float = 0.0
    mlp_wd: float = 0.05
    batch: int = 4096
    time_budget: float = 640.0  # seconds; no new seed starts if it would end past this


def real_features(dex: np.ndarray, csv_dir: Path = EXT_DIR):
    """types (N, 2), base stats (N, 6) and the 19x19 type chart per anonymous id from PokeAPI csvs;
    dex: Pokedex number per anonymous id (index 0 unused); type 0 = none"""
    pt = pd.read_csv(csv_dir / "pokemon_types.csv").query("pokemon_id <= 1025")
    types = np.zeros((1026, 2), int)
    types[pt.pokemon_id, pt.slot - 1] = pt.type_id
    ps = pd.read_csv(csv_dir / "pokemon_stats.csv").query("pokemon_id <= 1025")
    stats = np.zeros((1026, 6))
    stats[ps.pokemon_id, ps.stat_id - 1] = ps.base_stat
    te = pd.read_csv(csv_dir / "type_efficacy.csv").query("damage_type_id <= 18 and target_type_id <= 18")
    chart = np.ones((19, 19))
    chart[te.damage_type_id, te.target_type_id] = te.damage_factor / 100
    # float32 as the hillclimb's features.npz stored them
    return types[dex], stats[dex].astype(np.float32).astype(np.float64), chart.astype(np.float32)


def move_profiles(dex: np.ndarray, types: np.ndarray, csv_dir: Path = EXT_DIR):
    """best power x accuracy x same-type bonus (power capped at 150) per anonymous id, move type and
    class (physical, special), over (all learn methods, level-up only); and the same for priority
    moves. Both (2, N, 19, 2)."""
    moves = pd.read_csv(csv_dir / "moves.csv")
    moves = moves[moves.power.notna() & moves.damage_class_id.isin([2, 3])]
    learn = pd.read_csv(
        csv_dir / "pokemon_moves.csv", usecols=["pokemon_id", "move_id", "pokemon_move_method_id"]
    )
    anon_of_dex = pd.Series(np.arange(1, N_IDS), index=dex[1:])
    learn = learn.assign(anon=learn.pokemon_id.map(anon_of_dex)).dropna(subset=["anon"])
    learn = learn.merge(moves, left_on="move_id", right_on="id")
    anon = learn.anon.astype(int).values
    move_type, cls = learn.type_id.values, learn.damage_class_id.values - 2
    stab = (move_type == types[anon, 0]) | (move_type == types[anon, 1])
    value = (
        np.minimum(learn.power.values, 150.0)
        * learn.accuracy.fillna(100).values
        / 100
        * np.where(stab, 1.5, 1.0)
    )
    profile, priority = np.zeros((2, N_IDS, 19, 2)), np.zeros((2, N_IDS, 19, 2))
    for pool, in_pool in enumerate((np.ones(len(learn), bool), learn.pokemon_move_method_id.values == 1)):
        np.maximum.at(profile[pool], (anon[in_pool], move_type[in_pool], cls[in_pool]), value[in_pool])
        fast = in_pool & (learn.priority.values > 0)
        np.maximum.at(priority[pool], (anon[fast], move_type[fast], cls[fast]), value[fast])
    return profile, priority


def ability_onehots(dex: np.ndarray, csv_dir: Path = EXT_DIR) -> np.ndarray:
    """(N, 2 x abilities held by at least 4 species): one column for the regular and one for the
    hidden form of each ability"""
    held = pd.read_csv(csv_dir / "pokemon_abilities.csv")
    anon_of_dex = pd.Series(np.arange(1, N_IDS), index=dex[1:])
    held = held.assign(anon=held.pokemon_id.map(anon_of_dex)).dropna(subset=["anon"])
    counts = held.ability_id.value_counts()
    keep = np.sort(counts.index[counts >= 4].values)
    held = held[held.ability_id.isin(keep)]
    onehots = np.zeros((N_IDS, len(keep) * 2))
    onehots[
        held.anon.astype(int).values,
        np.searchsorted(keep, held.ability_id.values) * 2 + held.is_hidden.values,
    ] = 1
    return onehots


def build_features(dex: np.ndarray, csv_dir: Path = EXT_DIR) -> tuple[np.ndarray, np.ndarray]:
    """per-id features (N, F) and standardised pair features (N, N, K) for Pokedex numbers `dex`
    (per anonymous id, index 0 unused); N = N_IDS throughout this module"""
    types, stats, chart = real_features(dex, csv_dir)
    prof, prio = move_profiles(dex, types, csv_dir)
    id_features = pokemon_features(stats, types, prof, prio, ability_onehots(dex, csv_dir))
    return id_features, standardize(pair_features(types, stats, chart, prof, prio))


def level50(stats: np.ndarray) -> np.ndarray:
    """stats at level 50 with neutral natures: hp + 75.5, the others + 20.5"""
    L = stats + 20.5
    L[:, 0] = stats[:, 0] + 75.5
    return L


def damage_features(profile: np.ndarray, L: np.ndarray, defense: np.ndarray) -> list:
    """log fraction of the defender's hp per hit for the best physical and special move, and the
    best of both; each (N_attacker, N_defender)"""
    best = np.max(profile[:, :, None, :] * defense[None, :, :, None], axis=1)  # (N, N, class)
    attack, defend = L[:, [1, 3]], L[:, [2, 4]]
    damage = (22.0 * best * (attack[:, None, :] / defend[None, :, :]) / 50 + 2 * (best > 0)) * 0.925
    fraction = damage / L[None, :, 0:1]
    return [np.log(fraction[..., 0] + 0.02), np.log(fraction[..., 1] + 0.02), np.log(fraction.max(-1) + 0.02)]


def pair_features(types, stats, chart, prof, prio) -> np.ndarray:
    """directional features of a against b (N, N, K) from a level-50 damage model"""
    L = level50(stats)
    defense = chart[:, types[:, 0]] * np.where(types[:, 1] > 0, chart[:, types[:, 1]], 1.0)  # (19, N)
    defense[0] = 0
    pair = []
    for pool in range(2):  # all learnable moves, level-up moves
        pair += damage_features(prof[pool], L, defense) + damage_features(prio[pool], L, defense)
    pair.append(np.log2(np.maximum(defense[types[:, 0]], defense[types[:, 1]]) + 0.125))  # own types
    pair.append((prof[0].max(-1)[:, :, None] * (defense[None] >= 2) > 0).any(1).astype(float))  # coverage
    speed = L[:, 5]
    pair += [np.tanh((speed[:, None] - speed[None, :]) / 10.0), np.log(speed[:, None] / speed[None, :])]
    pair += [
        np.log(L[:, 1][:, None] / L[:, 2][None, :]),
        np.log(L[:, 3][:, None] / L[:, 4][None, :]),
        np.log(L[:, 0][:, None] * 1.0 / L[:, 0][None, :]),
    ]
    return np.stack(pair, -1).astype(np.float32)


def standardize(features: np.ndarray) -> np.ndarray:
    """standardise each pair feature with the mean and sd over the real pairs; the unused id 0's
    raw features are set to 0 first (so after standardising they are -mean / sd, never used)"""
    features[0] = 0
    features[:, 0] = 0
    real = features[1:, 1:].reshape(-1, features.shape[-1])
    return (features - real.mean(0)) / (real.std(0) + 1e-6)


def pokemon_features(stats, types, prof, prio, abilities) -> np.ndarray:
    """log stats, stat total, types, move profiles, has a priority move, abilities (N, F)"""
    log_stats = np.log(stats[1:])
    S = (np.log(np.maximum(stats, 1)) - log_stats.mean(0)) / log_stats.std(0)
    type_hot = np.zeros((N_IDS, 19))
    type_hot[np.arange(N_IDS), types[:, 0]] = 1
    type_hot[np.arange(N_IDS), types[:, 1]] += 1
    type_hot[:, 0] = 0
    moves = [np.log1p(prof[pool].reshape(N_IDS, -1)) / 5 for pool in range(2)]
    priority = (prio[0].max((1, 2)) > 0).astype(float)[:, None]
    total = (stats.sum(1, keepdims=True) - stats[1:].sum(1).mean()) / stats[1:].sum(1).std()
    features = np.concatenate([S, total, type_hot, *moves, priority, abilities], 1).astype(np.float32)
    features[0] = 0
    return features


class MatchupNet(nn.Module):
    """the logit of the module docstring: s, U, V are the per-id strength and latent factors"""

    def __init__(
        self,
        id_features: torch.Tensor,
        n_pair: int,
        hidden: int,
        dropout: float,
        emb: int = 32,
        rank: int = 16,
    ):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(id_features.shape[1], 128), nn.GELU(), nn.Linear(128, emb))
        self.free = nn.Parameter(torch.zeros(N_IDS, emb))
        self.s = nn.Parameter(torch.zeros(N_IDS))
        self.U = nn.Parameter(0.05 * torch.randn(N_IDS, rank))
        self.V = nn.Parameter(0.05 * torch.randn(N_IDS, rank))
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb + 2 * n_pair, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        self.register_buffer("id_features", id_features)

    def embed(self):
        return self.enc(self.id_features) + self.free

    def forward(self, a, b, pair_features, H=None):
        """logit that a beats b; H: the embeddings, when computed once for many calls"""
        H = self.embed() if H is None else H
        ha, hb, pab, pba = H[a], H[b], pair_features[a, b], pair_features[b, a]
        g_ab = self.mlp(torch.cat([ha, hb, pab, pba], -1)).squeeze(-1)
        g_ba = self.mlp(torch.cat([hb, ha, pba, pab], -1)).squeeze(-1)
        latent = self.s[a] - self.s[b] + (self.U[a] * self.V[b]).sum(-1) - (self.U[b] * self.V[a]).sum(-1)
        return g_ab - g_ba + latent


@dataclasses.dataclass
class Battles:
    """training battles as tensors: first and second id, score y in [0, 10], loss weight"""

    first: torch.Tensor
    second: torch.Tensor
    score: torch.Tensor
    weight: torch.Tensor


def train_one(id_features, pair_features, battles: Battles, seed: int, cfg: MatchupConfig) -> torch.Tensor:
    """fit one seed; returns the win probability table (N, N)"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = MatchupNet(id_features, pair_features.shape[-1], cfg.hidden, cfg.dropout).to(id_features.device)
    per_id = [p for n, p in net.named_parameters() if n in ("free", "U", "V")]  # no weight decay
    rest = [p for n, p in net.named_parameters() if n not in ("free", "U", "V")]
    groups = [{"params": rest, "weight_decay": cfg.mlp_wd}, {"params": per_id, "weight_decay": 0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    n = len(battles.first)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, cfg.lr, total_steps=cfg.epochs * -(-n // cfg.batch), pct_start=0.1
    )
    net.train()
    for _ in range(cfg.epochs):
        for idx in torch.randperm(n, device=id_features.device).split(cfg.batch):
            a, b, w = battles.first[idx], battles.second[idx], battles.weight[idx]
            logit = net(a, b, pair_features)
            bce = F.binary_cross_entropy_with_logits(logit, battles.score[idx] / 10, reduction="none")
            ids = torch.cat([a, b])
            sizes = [(t[ids] ** 2).sum(-1).mean() for t in (net.free, net.U, net.V)]
            opt.zero_grad(set_to_none=True)
            ((bce * w).sum() / w.sum() + cfg.emb_l2 * sum(sizes)).backward()
            opt.step()
            sched.step()
    return win_table(net, pair_features)


@torch.no_grad()
def win_table(net: MatchupNet, pair_features: torch.Tensor) -> torch.Tensor:
    """(N, N) probability that a beats b, row by row"""
    net.eval()
    dev = pair_features.device
    T = torch.zeros(N_IDS, N_IDS, device=dev)
    H, everyone = net.embed(), torch.arange(N_IDS, device=dev)
    for i in range(1, N_IDS):
        T[i] = torch.sigmoid(net(torch.full((N_IDS,), i, device=dev), everyone, pair_features, H))
    return T


def training_battles(pairs: dict, pseudo: dict | None, cfg: MatchupConfig, dev: str) -> Battles:
    """labeled pairs (weight 1) and pseudo pairs (weight confidence * pseudo_weight), from dicts of
    a, b, y (and w for pseudo pairs)"""
    pseudo = pseudo or dict(a=np.zeros(0, int), b=np.zeros(0, int), y=np.zeros(0), w=np.zeros(0))
    a, b = (torch.tensor(np.concatenate([pairs[k], pseudo[k]]), device=dev).long() for k in "ab")
    y = np.concatenate([pairs["y"], pseudo["y"]]).astype(np.float32)
    w = np.concatenate([np.ones(len(pairs["a"])), cfg.pseudo_weight * pseudo["w"].astype(np.float32)])
    return Battles(a, b, torch.tensor(y, device=dev), torch.tensor(w.astype(np.float32), device=dev))


def fit_table(
    id_features: np.ndarray,
    pair_features: np.ndarray,
    pairs: dict,
    pseudo: dict | None,
    cfg: MatchupConfig | None = None,
) -> np.ndarray:
    """score table (N, N) from labeled pairs (a, b, y) and optional pseudo pairs (a, b, y, w)"""
    cfg = cfg or MatchupConfig()
    dev = device()
    id_features, pair_features = (
        torch.tensor(id_features, device=dev),
        torch.tensor(pair_features, device=dev),
    )
    battles = training_battles(pairs, pseudo, cfg, dev)
    T, seeds, t0 = 0, 0, time.time()
    for seed in range(cfg.seeds):
        elapsed = time.time() - t0
        if seeds and elapsed + elapsed / seeds > cfg.time_budget:
            break
        T = T + train_one(id_features, pair_features, battles, seed, cfg)
        seeds += 1
    log.info(f"seeds used {seeds}, train time {time.time() - t0:.0f} s")
    T = T / seeds
    return (10 * T).cpu().numpy().astype(np.float32)


def dex_of_anon(mapping: Path) -> np.ndarray:
    """Pokedex number per anonymous id (index 0 unused)"""
    m = np.load(mapping)
    dex = np.zeros(N_IDS, int)
    dex[m["anon"]] = m["dex"]
    return dex


def matchup_command(
    mode: str,
    out: Path,
    pseudo_pairs: Path | None = None,
    mapping: Path = MAPPING,
    split: Path = SPLIT,
    cache: Path = Path("cache.npz"),
) -> None:
    """Fit the matchup score table of every pair of anonymous ids.

    mode: "split" leaves out the local test rows, also writes <out>_valrows.npy and prints the
    true-id RMSE on them; "full" uses every labeled row. pseudo_pairs: from
    `pokewars pseudo-pairs`; leave out for the first fit.
    """
    if mode not in ("split", "full"):
        raise ValueError("mode must be split or full")
    c = load_cache(cache)
    lab = np.where(c["id1"] >= 0)[0]
    keep = ~np.isin(lab, np.load(split)["test_rows"]) if mode == "split" else np.ones(len(lab), bool)
    a, b, y = c["id1"][lab], c["id2"][lab], c["y"][lab]
    id_features, pair_features = build_features(dex_of_anon(mapping))
    pseudo = dict(np.load(pseudo_pairs)) if pseudo_pairs else None
    T = fit_table(id_features, pair_features, dict(a=a[keep], b=b[keep], y=y[keep]), pseudo)
    np.save(out, T)
    if mode == "split":
        np.save(valrows_path(out), np.where(~keep)[0])
        log.info(f"true-id rmse on the local test rows: {rmse(T[a[~keep], b[~keep]], y[~keep]):.4f}")
    log.info(f"saved {out}")
