# cpu matchup experiments on the local split (val = split.npz test_rows, train = other labeled + pseudo pairs)
# usage: fable_matchup.py VARIANT OUTDIR   (variants: base, sym, dim48, mlp, mlpsym)
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "src")
from realfeat import real_features, effectiveness
torch.set_num_threads(6)
var, out = sys.argv[1], sys.argv[2]
c = np.load("cache.npz"); lab = np.where(c["id1"] >= 0)[0]
a, b, y = c["id1"][lab], c["id2"][lab], c["y"][lab]
va = np.isin(lab, np.load("split.npz")["test_rows"])
p = np.load("pseudo_pairs_split.npz")
A = np.concatenate([a[~va], p["a"]]); B = np.concatenate([b[~va], p["b"]]); Y = np.concatenate([y[~va], p["y"]])
W = np.concatenate([np.ones((~va).sum(), np.float32), p["w"]])
if "nops" in var: A, B, Y, W = a[~va], b[~va], y[~va], np.ones((~va).sum(), np.float32)
A, B, Y, W = (torch.tensor(v) for v in (A, B, Y, W))
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
types, stats, chart = real_features(); effraw = effectiveness(types, chart); eff = np.log2(effraw + 0.125)
E = torch.tensor(eff[np.ix_(dex, dex)], dtype=torch.float32)
S = torch.tensor((stats[dex] - stats[1:].mean(0)) / stats[1:].std(0), dtype=torch.float32)
n = 1026
ty = torch.zeros(n, 19); ty[torch.arange(n), torch.tensor(types[dex, 0])] = 1; ty[torch.arange(n), torch.tensor(types[dex, 1])] += 1; ty = ty[:, 1:]
t1i, t2i = torch.tensor(types[dex, 0]), torch.tensor(types[dex, 1]); lv = torch.tensor(np.searchsorted([0.1, 0.3, 0.75, 1.5, 3], effraw[np.ix_(dex, dex)]))  # eff level 0..5
rm = lambda t: float(np.sqrt(((t[a[va], b[va]] - y[va]) ** 2).mean()))

def fit(seed, d=16, lam=10.0, steps=4000, sym=False, mlp=False):
    torch.manual_seed(seed)
    s = torch.zeros(n, requires_grad=True)
    U = (0.1 * torch.randn(n, d)).requires_grad_(); V = (0.1 * torch.randn(n, d)).requires_grad_()
    we = torch.zeros(1, requires_grad=True); ws = torch.zeros(6, requires_grad=True); Wq = torch.zeros(6, 6, requires_grad=True)
    k = torch.tensor(3.0, requires_grad=True); P = [s, U, V, we, ws, Wq, k]
    if sym:
        g = torch.zeros(n, requires_grad=True); Gs = (0.1 * torch.randn(n, 8)).requires_grad_(); c0 = torch.zeros(1, requires_grad=True); P += [g, Gs, c0]
    if "tt" in var:
        G = torch.zeros(19, 19, requires_grad=True); gl = torch.zeros(6, requires_grad=True); P += [G, gl]
    if "it" in var.split("_"):
        O = torch.zeros(n, 19, requires_grad=True); Dm = torch.zeros(n, 19, requires_grad=True); P += [O, Dm]
    net = None
    if mlp:
        X = torch.cat([S, ty], 1); emb = (0.1 * torch.randn(n, 24)).requires_grad_(); P.append(emb)
        h = 256; net = nn.Sequential(nn.Linear(2 * (24 + 24) + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        nn.init.zeros_(net[-1].weight); P += list(net.parameters())
    opt = torch.optim.Adam(P, lr=0.03 if not mlp else 0.01); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    def table_lin():
        M = U @ V.T; q = S @ Wq @ S.T
        z = s[:, None] - s[None, :] + M - M.T + we * (E - E.T) + (S @ ws)[:, None] - (S @ ws)[None, :] + q - q.T
        if "tt" in var:
            Gm = G * (torch.arange(19) > 0)[:, None] * (torch.arange(19) > 0)[None, :]
            at = Gm[t1i][:, t1i] + Gm[t1i][:, t2i] + Gm[t2i][:, t1i] + Gm[t2i][:, t2i] + gl[lv]; z = z + at - at.T
        if "it" in var.split("_"):
            m0 = (torch.arange(19) > 0).float(); Om, Dq = O * m0, Dm * m0
            at2 = Om[:, t1i] + Om[:, t2i] + (Dq[:, t1i] + Dq[:, t2i]).T; z = z + at2 - at2.T
        if sym: z = z + c0 + g[:, None] + g[None, :] + Gs[:, :4] @ Gs[:, 4:].T + Gs[:, 4:] @ Gs[:, :4].T
        return z
    def mlp_pairs(ia, ib):
        xa = torch.cat([emb[ia], X[ia]], 1); xb = torch.cat([emb[ib], X[ib]], 1)
        f = lambda p, q, i, j: net(torch.cat([p, q, E[i, j][:, None], E[j, i][:, None]], 1))[:, 0]
        if "mlpsym" in var: return f(xa, xb, ia, ib)
        return f(xa, xb, ia, ib) - f(xb, xa, ib, ia)
    N = len(A)
    for st in range(steps):
        opt.zero_grad()
        if mlp:
            idx = torch.randint(0, N, (16384,)); z = k * (table_lin()[A[idx], B[idx]] + mlp_pairs(A[idx], B[idx]))
            l = (F.binary_cross_entropy_with_logits(z, Y[idx] / 10, reduction="none") * W[idx]).sum() / W[idx].sum()
        else:
            z = k * table_lin()[A, B]
            l = (F.binary_cross_entropy_with_logits(z, Y / 10, reduction="none") * W).sum() / W.sum()
        (l + lam * ((U ** 2).sum() + (V ** 2).sum()) / N + (1e-5 * (emb ** 2).sum() if mlp else 0)).backward(); opt.step(); sched.step()
    with torch.no_grad():
        Z = table_lin()
        if mlp:
            ia, ib = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"); ia, ib = ia.flatten(), ib.flatten()
            Z = Z + torch.cat([mlp_pairs(ia[i:i + 65536], ib[i:i + 65536]) for i in range(0, n * n, 65536)]).view(n, n)
        return (10 * torch.sigmoid(k * Z)).numpy()

kw = dict(sym="sym" in var and "mlp" not in var, mlp="mlp" in var)
if "dim48" in var: kw.update(d=48, lam=10)
if "dim32" in var: kw.update(d=32)
if "lam3" in var: kw.update(lam=3)
if "lam30" in var: kw.update(lam=30)
if "mlp" in var: kw.update(steps=6000)
T = 0; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for sd in range(ns):
    t0 = time.time(); t = fit(sd, **kw); T = T + t / ns
    print(f"{var} seed {sd} val rmse {rm(t):.4f} ensemble {rm(T * ns / (sd + 1)):.4f}  ({time.time() - t0:.0f}s)", flush=True)
np.save(f"{out}/T_{var}.npy", T)
