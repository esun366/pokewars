# vectorized 1v1 pokemon battle simulator over many (a, b) dex pairs at once, a listed first
# monte carlo (simulate), a fast analytic version (analytic) and a crude one (expected)
# a variant is a dict overriding DEFAULT
import numpy as np
import sys; sys.path.insert(0, "src")
from realfeat import real_features

DEFAULT = dict(
    level=50,          # level used in the damage formula and level stats
    stats="base",      # "base": raw base stats; "level": converted with iv/ev below
    iv=31, ev=0,
    power=80,          # move base power
    stab=1.5,
    # per-hit move choice over own type x {phys, spec}: higher, best, type1, none (typeless),
    # rand_type (uniform own type), rand_all (uniform over all); see candidates()
    move="higher",
    rand=(0.85, 1.0),  # uniform random factor range, None for fixed 1.0
    crit=0.0,          # crit probability per hit
    crit_mult=1.5,
    acc=1.0,           # hit chance per attack
    floor=False,       # integer flooring as in the games
    tie="random",      # speed tie: "random" (50/50) or "first" (a moves first)
    kmax=48,           # attacks per side before the battle is a draw (0.5)
)

_F = None
def feats():
    global _F
    if _F is None: _F = real_features()
    return _F

def level_stats(stats, p):
    if p["stats"] == "base": return stats.astype(float)
    L, core = p["level"], 2 * stats + p["iv"] + p["ev"] // 4
    out = np.floor(core * L / 100) + 5
    out[:, 0] = np.floor(core[:, 0] * L / 100) + L + 10
    return out

def candidates(att, dfn, p):
    # per-hit damage candidates (P, 4) = [t1 phys, t1 spec, t2 phys, t2 spec] and choice probs (P, 4)
    types, stats, chart = feats()
    S = level_stats(stats, p)
    L = p["level"]
    ratio = np.stack([S[att, 1] / S[dfn, 2], S[att, 3] / S[dfn, 4]], 1)  # (P, 2)
    base = (2 * L / 5 + 2) * p["power"] * ratio / 50 + 2
    if p["floor"]: base = np.floor(np.floor((2 * L // 5 + 2) * p["power"] * ratio) / 50) + 2
    def eff(t):
        e = chart[t, types[dfn, 0]] * np.where(types[dfn, 1] > 0, chart[t, types[dfn, 1]], 1.0)
        return e
    has2 = types[att, 1] > 0
    if p["move"] == "none":
        mult = np.ones((len(att), 2))
    else:
        mult = p["stab"] * np.stack([eff(types[att, 0]), np.where(has2, eff(types[att, 1]), 0)], 1)
    dm = (mult[:, :, None] * base[:, None, :]).reshape(-1, 4)  # (P, type, cat) -> (P, 4)
    valid = np.stack([np.ones(len(att), bool)] * 2 + [has2] * 2, 1)
    if p["move"] == "none": valid[:, 2:] = False
    hi_cat = (S[att, 1] < S[att, 3]).astype(int)  # 0 phys, 1 spec
    cat_ok = np.zeros((len(att), 4), bool); cat_ok[np.arange(len(att)), hi_cat] = True
    cat_ok[np.arange(len(att)), 2 + hi_cat] = True
    m = p["move"]
    pr = np.zeros((len(att), 4))
    if m in ("higher", "best", "type1", "none"):
        ok = valid & (cat_ok if m != "best" else True)
        if m == "type1": ok[:, 2:] = False
        k = np.where(ok, dm, -1).argmax(1); pr[np.arange(len(att)), k] = 1
    elif m == "rand_type":
        ok = valid & cat_ok; pr = ok / ok.sum(1, keepdims=True)
    elif m == "rand_all":
        pr = valid / valid.sum(1, keepdims=True)
    return dm, pr

def speed_first(a, b, p):
    S = level_stats(feats()[1], p)
    sa, sb = S[a, 5], S[b, 5]
    return np.where(sa > sb, 1.0, np.where(sa < sb, 0.0, 0.5 if p["tie"] == "random" else 1.0))

def ko_turns_mc(dm, pr, hp, n, p, rng, budget=3e7):
    # samples of attacks needed to ko, shape (P, n) float32; inf if not within kmax attacks
    P, K = len(hp), p["kmax"]
    out = np.full((P, n), np.inf, np.float32)
    lo, hi = p["rand"] if p["rand"] else (1.0, 1.0)
    cum_pr = np.cumsum(pr, 1)
    # cheap bound on attacks needed so short battles use few columns
    dmax = (dm * (pr > 0)).max(1) * hi * (p["crit_mult"] if p["crit"] > 0 else 1)
    order = np.argsort(-dmax / hp)  # easiest kos first
    chunk = max(1, int(budget // (n * K)))
    for s in range(0, P, chunk):
        j = order[s:s + chunk]
        sh = (len(j), n, K)
        u = rng.random(sh, dtype=np.float32)
        idx = (u[..., None] > cum_pr[j, None, None, :-1].astype(np.float32)).sum(-1)
        d = np.take_along_axis(dm[j].astype(np.float32), idx.reshape(len(j), -1), 1).reshape(sh)
        if p["rand"]: d *= rng.uniform(lo, hi, sh).astype(np.float32)
        if p["crit"] > 0: d *= np.where(rng.random(sh, dtype=np.float32) < p["crit"], p["crit_mult"], 1).astype(np.float32)
        if p["floor"]: d = np.floor(d)
        if p["acc"] < 1: d *= rng.random(sh, dtype=np.float32) < p["acc"]
        cum = np.cumsum(d, 2)
        t = (cum < hp[j, None, None]).sum(2) + 1.0
        t[t > K] = np.inf
        out[j] = t
    return out

def simulate(a, b, p=None, n=256, seed=0):
    # monte carlo win rate of a (draws 0.5): faster attacks first, alternate until one faints
    p = {**DEFAULT, **(p or {})}; rng = np.random.default_rng(seed)
    a = np.asarray(a); b = np.asarray(b)
    S = level_stats(feats()[1], p)
    Ta = ko_turns_mc(*candidates(a, b, p), S[b, 0], n, p, rng)
    Tb = ko_turns_mc(*candidates(b, a, p), S[a, 0], n, p, rng)
    first = rng.random((len(a), n)) < speed_first(a, b, p)[:, None]
    win = np.where(first, Ta <= Tb, Ta < Tb).astype(np.float32)
    win[np.isinf(Ta) & np.isinf(Tb)] = 0.5
    return win.mean(1)

def _cdf_hits(dmg, hp, k, p):
    # P(k hits >= hp) with damage dmg * roll * crit, normal approx for the sum (exact-ish for k=1)
    from scipy.stats import norm
    lo, hi = p["rand"] if p["rand"] else (1.0, 1.0)
    c, cm = p["crit"], p["crit_mult"]
    if k == 1:  # mixture of crit / no crit, each uniform
        def unif_sf(x, m):
            w = dmg * m * (hi - lo)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(w > 0, np.clip((dmg * m * hi - x) / w, 0, 1), (dmg * m * hi >= x).astype(float))
        return (1 - c) * unif_sf(hp, 1.0) + c * unif_sf(hp, cm)
    m1 = (lo + hi) / 2; v1 = (hi - lo) ** 2 / 12
    cmean = 1 + c * (cm - 1); c2 = c * cm ** 2 + (1 - c)
    mu = m1 * cmean; var = (v1 + m1 ** 2) * c2 - mu ** 2
    mean = k * dmg * mu; sd = np.sqrt(k * var) * dmg
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, norm.sf((hp - mean) / sd), (mean >= hp).astype(float))
    return np.where(dmg > 0, out, 0.0)

def analytic(a, b, p=None):
    # win rate of a from hits-to-ko distributions of both sides; deterministic move choice only,
    # misses handled by the negative binomial over attempts
    p = {**DEFAULT, **(p or {})}
    assert p["move"] in ("higher", "best", "type1", "none")
    a = np.asarray(a); b = np.asarray(b)
    S = level_stats(feats()[1], p); K = p["kmax"]
    def F(att, dfn):
        dm, pr = candidates(att, dfn, p); d = (dm * pr).sum(1)
        H = np.stack([_cdf_hits(d, S[dfn, 0], k, p) for k in range(K + 1)], 1)  # P(hits needed <= k)
        H = np.maximum.accumulate(H, 1)
        if p["acc"] < 1:  # P(attempts <= k) = sum_h P(hits needed = h) P(at least h hits in k)
            from scipy.stats import binom
            ph = np.diff(H, axis=1)  # h = 1..K
            ks = np.arange(K + 1); hs = np.arange(1, K + 1)
            B = binom.sf(hs[:, None] - 1, ks[None, :], p["acc"])  # (h, k)
            H = ph @ B
        return H
    Fa, Fb = F(a, b), F(b, a)
    pk = np.diff(Fa, axis=1)  # P(Ta = k), k = 1..K
    w_first = (pk * (1 - Fb[:, :-1])).sum(1); w_second = (pk * (1 - Fb[:, 1:])).sum(1)
    neither = (1 - Fa[:, -1]) * (1 - Fb[:, -1])
    pa = speed_first(a, b, p)
    return pa * w_first + (1 - pa) * w_second + 0.5 * neither

def expected(a, b, p=None):
    # deterministic turns-to-ko with mean damage: crude baseline
    p = {**DEFAULT, **(p or {})}
    a = np.asarray(a); b = np.asarray(b)
    S = level_stats(feats()[1], p)
    da = (lambda d, q: (d * q).sum(1))(*candidates(a, b, p)); db = (lambda d, q: (d * q).sum(1))(*candidates(b, a, p))
    with np.errstate(divide="ignore"):
        Ta = np.ceil(S[b, 0] / da); Tb = np.ceil(S[a, 0] / db)
    return np.where(Ta < Tb, 1.0, np.where(Ta > Tb, 0.0, speed_first(a, b, p)))

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    a = rng.integers(1, 1026, 2000); b = rng.integers(1, 1026, 2000)
    for v in [{}, dict(crit=1 / 24, acc=0.9)]:
        m = simulate(a, b, v, n=2048); an = analytic(a, b, v); ex = expected(a, b, v)
        print(v, "mc vs analytic rmse (x10):", np.sqrt(np.mean((m - an) ** 2)) * 10,
              "mc vs expected:", np.sqrt(np.mean((m - ex) ** 2)) * 10,
              "antisym mc:", np.abs(m + simulate(b, a, v, n=2048, seed=3) - 1).mean(),
              "frac 0/1:", np.mean((m == 0) | (m == 1)))
