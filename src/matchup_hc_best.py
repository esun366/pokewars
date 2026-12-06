"""Neural antisymmetric matchup model.

logit(a,b) = g(a,b) - g(b,a) + s_a - s_b + U_a.V_b - U_b.V_a
g = MLP([h_a, h_b, P_ab, P_ba]); h = encoder(per-Pokemon features: stats, types, learnset
type/power profile, abilities) + free per-id embedding. P = directional pair features computed
from a level-50 damage model (best move per class with STAB/type effectiveness/accuracy,
fraction of HP per hit, hits to KO, priority hits, speed order). Weighted BCE on y/10,
pseudo pairs weighted by w * pw. Ensemble of seeds.
"""
import csv, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

try:
    from hillclimb import spaces
    P_ = spaces.params()
except Exception:
    P_ = {}
HID = int(P_.get("hidden", 1024))
EPOCHS = int(P_.get("epochs", 100))
SEEDS = int(P_.get("seeds", 3))
WD_EMB = float(P_.get("emb_l2", 1e-4))
PW = float(P_.get("pseudo_w", 0.5))
LR = float(P_.get("lr", 2e-3))
DROP = float(P_.get("dropout", 0.0))
MWD = float(P_.get("mlp_wd", 0.05))
BS = int(P_.get("batch", 4096))
BUDGET = float(os.environ.get("C3_BUDGET", 640))
N = 1026


def _read(path):
    with open(path) as fh:
        r = csv.reader(fh); h = next(r)
        return h, list(r)


def build_features(data_dir):
    f = np.load(f"{data_dir}/features.npz")
    dex, types, stats, chart = f["dex"], f["types"], f["stats"].astype(np.float64), f["chart"]
    d2a = {int(d): i for i, d in enumerate(dex) if i > 0}
    # moves
    _, mv = _read(f"{data_dir}/moves.csv")
    minfo = {}
    for r in mv:
        if r[4] == "" or r[9] not in ("2", "3"):
            continue
        pw = float(r[4]); acc = float(r[6]) / 100 if r[6] else 1.0
        minfo[int(r[0])] = (int(r[3]), pw, acc, int(r[7]), int(r[9]) - 2)
    pools = [set() for _ in range(2)]  # 0: all methods, 1: level-up only
    learn = [[set() for _ in range(N)] for _ in range(2)]
    _, pm = _read(f"{data_dir}/pokemon_moves.csv")
    for r in pm:
        a = d2a.get(int(r[0]))
        if a is None:
            continue
        m = int(r[2])
        if m not in minfo:
            continue
        learn[0][a].add(m)
        if r[3] == "1":
            learn[1][a].add(m)
    # power profile: best (power*acc*stab) per pool, type, class ; also priority best
    prof = np.zeros((2, N, 19, 2))
    prio = np.zeros((2, N, 19, 2))
    for p in range(2):
        for a in range(1, N):
            for m in learn[p][a]:
                t, pw, acc, pr, c = minfo[m]
                pw = min(pw, 150.0)
                v = pw * acc * (1.5 if t in (types[a, 0], types[a, 1]) else 1.0)
                if v > prof[p, a, t, c]:
                    prof[p, a, t, c] = v
                if pr > 0 and v > prio[p, a, t, c]:
                    prio[p, a, t, c] = v
    # abilities
    _, pa = _read(f"{data_dir}/pokemon_abilities.csv")
    ab = {}
    for r in pa:
        a = d2a.get(int(r[0]))
        if a is not None:
            ab.setdefault(int(r[1]), []).append((a, r[2] == "1"))
    keep = sorted(k for k, v in ab.items() if len(v) >= 4)
    AB = np.zeros((N, len(keep) * 2))
    for j, k in enumerate(keep):
        for a, hid in ab[k]:
            AB[a, j * 2 + hid] = 1
    # level-50 stats
    L = np.zeros_like(stats)
    L[:, 0] = stats[:, 0] + 75.5
    L[:, 1:] = stats[:, 1:] + 20.5
    # defender effectiveness eff[t, b]
    effD = chart[:, types[:, 0]] * np.where(types[:, 1] > 0, chart[:, types[:, 1]], 1.0)  # (19,N)
    effD[0] = 0
    pair = []
    for p in range(2):
        for src in (prof[p], prio[p]):
            # best base (power*eff) per class: (N_a, N_b, 2)
            best = np.max(src[:, :, None, :] * effD[None, :, :, None], axis=1)
            atk = L[:, [1, 3]]; dfn = L[:, [2, 4]]
            dmg = (22.0 * best * (atk[:, None, :] / dfn[None, :, :]) / 50 + 2 * (best > 0)) * 0.925
            frac = dmg / L[None, :, 0:1]
            fr = np.log(frac + 0.02)
            pair += [fr[..., 0], fr[..., 1], np.log(frac.max(-1) + 0.02)]
            if src is prof[p]:
                hk = np.ceil(1.0 / np.maximum(frac.max(-1), 1e-3))
                pair.append(np.log(np.minimum(hk, 20)))
    # type effectiveness of own types (baseline E)
    m = effD.copy()
    E = np.maximum(m[types[:, 0]], m[types[:, 1]])
    pair.append(np.log2(E + 0.125))
    # coverage: number of types with super effective available
    se = (prof[0].max(-1)[:, :, None] * (effD[None] >= 2) > 0).any(1).astype(float)
    pair.append(se)
    # speed order
    sp = L[:, 5]
    ds = sp[:, None] - sp[None, :]
    pair += [np.tanh(ds / 10.0), np.log(sp[:, None] / sp[None, :])]
    # atk/def ratios
    pair += [np.log(L[:, 1][:, None] / L[:, 2][None, :]), np.log(L[:, 3][:, None] / L[:, 4][None, :]),
             np.log(L[:, 0][:, None] * 1.0 / L[:, 0][None, :])]
    PF = np.stack(pair, -1).astype(np.float32)  # (N,N,K)
    PF[0] = 0; PF[:, 0] = 0
    mu = PF[1:, 1:].reshape(-1, PF.shape[-1]).mean(0); sd = PF[1:, 1:].reshape(-1, PF.shape[-1]).std(0) + 1e-6
    PF = (PF - mu) / sd
    # per-pokemon features
    st = np.log(stats[1:]); S = (np.log(np.maximum(stats, 1)) - st.mean(0)) / st.std(0)
    T1 = np.zeros((N, 19)); T1[np.arange(N), types[:, 0]] = 1; T1[np.arange(N), types[:, 1]] += 1; T1[:, 0] = 0
    PR = np.log1p(prof[0].reshape(N, -1)) / 5; PL = np.log1p(prof[1].reshape(N, -1)) / 5
    PRI = (prio[0].max((1, 2)) > 0).astype(float)[:, None]
    bst = (stats.sum(1, keepdims=True) - stats[1:].sum(1).mean()) / stats[1:].sum(1).std()
    X = np.concatenate([S, bst, T1, PR, PL, PRI, AB], 1).astype(np.float32)
    X[0] = 0
    return X, PF


class Net(nn.Module):
    def __init__(self, X, K, hid, emb=32, rank=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(X.shape[1], 128), nn.GELU(), nn.Linear(128, emb))
        self.free = nn.Parameter(torch.zeros(N, emb))
        self.s = nn.Parameter(torch.zeros(N))
        self.U = nn.Parameter(0.05 * torch.randn(N, rank)); self.V = nn.Parameter(0.05 * torch.randn(N, rank))
        self.mlp = nn.Sequential(nn.Linear(2 * emb + 2 * K, hid), nn.GELU(), nn.Dropout(DROP), nn.Linear(hid, hid),
                                 nn.GELU(), nn.Dropout(DROP), nn.Linear(hid, hid // 2), nn.GELU(), nn.Linear(hid // 2, 1))
        self.register_buffer("X", X)

    def H(self):
        return self.enc(self.X) + self.free

    def forward(self, a, b, PF, H=None):
        H = self.H() if H is None else H
        ha, hb = H[a], H[b]; pab, pba = PF[a, b], PF[b, a]
        g1 = self.mlp(torch.cat([ha, hb, pab, pba], -1)).squeeze(-1)
        g2 = self.mlp(torch.cat([hb, ha, pba, pab], -1)).squeeze(-1)
        lat = self.s[a] - self.s[b] + (self.U[a] * self.V[b]).sum(-1) - (self.U[b] * self.V[a]).sum(-1)
        return g1 - g2 + lat


def train(X, PF, A, B, Y, W, seed, dev, evalset=None):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(X, PF.shape[-1], HID).to(dev)
    big = [p for n, p in net.named_parameters() if n in ("free", "U", "V")]
    rest = [p for n, p in net.named_parameters() if n not in ("free", "U", "V")]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": MWD}, {"params": big, "weight_decay": 0}], lr=LR)
    n = len(A); bs = BS; steps = EPOCHS * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    it = 0
    for ep in range(EPOCHS):
        perm = torch.randperm(n, device=dev)
        net.train()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            a, b = A[idx], B[idx]
            lo = net(a, b, PF)
            l = (F.binary_cross_entropy_with_logits(lo, Y[idx] / 10, reduction="none") * W[idx]).sum() / W[idx].sum()
            ids = torch.cat([a, b])
            reg = WD_EMB * ((net.free[ids] ** 2).sum(-1).mean() + (net.U[ids] ** 2).sum(-1).mean()
                            + (net.V[ids] ** 2).sum(-1).mean())
            opt.zero_grad(set_to_none=True); (l + reg).backward(); opt.step(); sched.step(); it += 1
        if evalset is not None and (ep % 10 == 9 or ep == EPOCHS - 1):
            ea, eb, ey = evalset
            net.eval()
            with torch.no_grad():
                pr = 10 * torch.sigmoid(net(ea, eb, PF))
                print(f"seed {seed} ep {ep} val rmse {torch.sqrt(((pr - ey) ** 2).mean()).item():.4f}", flush=True)
    net.eval()
    T = torch.zeros(N, N, device=dev)
    with torch.no_grad():
        H = net.H(); ar = torch.arange(N, device=dev)
        for i in range(1, N):
            T[i] = torch.sigmoid(net(torch.full((N,), i, device=dev), ar, PF, H))
    return T


def fit(data_dir):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("HILLCLIMB_CPUS", "1")))
    base_seed = int(os.environ.get("HILLCLIMB_REPLICATE_SEED", "0"))
    X, PF = build_features(data_dir)
    X = torch.tensor(X, device=dev); PF = torch.tensor(PF, device=dev)
    d, p = np.load(f"{data_dir}/pairs.npz"), np.load(f"{data_dir}/pseudo.npz")
    a, b, y = d["a"], d["b"], d["y"].astype(np.float32)
    w = np.ones(len(a), np.float32)
    evalset = None
    if os.environ.get("C3_VAL"):
        rng = np.random.default_rng(123); m = rng.random(len(a)) < 0.1
        evalset = tuple(torch.tensor(v[m], device=dev) for v in (a, b, y))
        a, b, y, w = a[~m], b[~m], y[~m], w[~m]
    A, B, Y, W = (torch.tensor(np.concatenate(v), device=dev) for v in (
        (a, p["a"]), (b, p["b"]), (y, p["y"].astype(np.float32)), (w, PW * p["w"].astype(np.float32))))
    A, B = A.long(), B.long()
    T, k, t0 = 0, 0, time.time()
    for s in range(SEEDS):
        el = time.time() - t0
        if k > 0 and el + el / k > BUDGET:
            break
        T = T + train(X, PF, A, B, Y, W, base_seed * 100 + s, dev, evalset); k += 1
    T = T / k
    print("seeds used", k, "train time", time.time() - t0, flush=True)
    if evalset is not None:
        ea, eb, ey = evalset
        print("ensemble val rmse", torch.sqrt(((10 * T[ea.long(), eb.long()] - ey) ** 2).mean()).item())
    return (10 * T).cpu().numpy().astype(np.float64)
