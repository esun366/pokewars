# antisymmetric bilinear matchup model fit with bce on score/10; writes the full id-by-id score table
# usage: matchup.py OUT.npy [--val] [--pseudo pseudo.npz] [--dim 16] [--lam 10] [--seeds 5] [--real]
import sys, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, "src")
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--val", action="store_true")
ap.add_argument("--pseudo", default=""); ap.add_argument("--dim", type=int, default=16); ap.add_argument("--lam", type=float, default=10)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--real", action="store_true")
ap.add_argument("--split", default="", help="split.npz: validate on its test_rows")
ap.add_argument("--holdfrom", default="", help="probs npz: validate on rows touching its held-out images")
args = ap.parse_args()
dev = "cuda"
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
a = L.pokemon_id1.astype(int).values; b = L.pokemon_id2.astype(int).values; y = L.result.values.astype(np.float32)
va = np.zeros(len(a), bool)
if args.val and args.split:
    va = np.isin(L.index.values, np.load(args.split)["test_rows"])
elif args.val and args.holdfrom:
    c = np.load("cache.npz"); h = np.load(args.holdfrom)["hold_img"]
    va = np.isin(c["tr1"][c["id1"] >= 0], h) | np.isin(c["tr2"][c["id1"] >= 0], h)
elif args.val: va[np.random.RandomState(0).permutation(len(a))[:20000]] = True
print("val rows", va.sum(), flush=True)
A, B, Y, W = a[~va], b[~va], y[~va], np.ones((~va).sum(), np.float32)
if args.pseudo:
    p = np.load(args.pseudo); A = np.concatenate([A, p["a"]]); B = np.concatenate([B, p["b"]])
    Y = np.concatenate([Y, p["y"]]); W = np.concatenate([W, p["w"]])
A, B, Y, W = (torch.tensor(v, device=dev) for v in (A, B, Y, W))

feat = None
if args.real:
    # real-pokemon side features per anon id: type-chart effectiveness and base stats via mapping.npz
    from realfeat import real_features, effectiveness
    mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
    types, stats, chart = real_features(); eff = np.log2(effectiveness(types, chart) + 0.125)
    E = torch.tensor(eff[np.ix_(dex, dex)], dtype=torch.float32, device=dev)
    S = torch.tensor((stats[dex] - stats[1:].mean(0)) / stats[1:].std(0), dtype=torch.float32, device=dev)
    feat = (E, S)

def fit(seed):
    torch.manual_seed(seed); n = 1026; d = args.dim
    s = torch.zeros(n, device=dev, requires_grad=True)
    U = (0.1 * torch.randn(n, d, device=dev)).requires_grad_(); V = (0.1 * torch.randn(n, d, device=dev)).requires_grad_()
    P = [s, U, V]
    if feat:
        we = torch.zeros(1, device=dev, requires_grad=True); ws = torch.zeros(6, device=dev, requires_grad=True)
        Wq = torch.zeros(6, 6, device=dev, requires_grad=True); P += [we, ws, Wq]
    k = torch.tensor(3.0, device=dev, requires_grad=True); P.append(k)
    opt = torch.optim.Adam(P, lr=0.03); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    def table():
        M = U @ V.T; z = s[:, None] - s[None, :] + M - M.T
        if feat:
            E, S = feat; q = S @ Wq @ S.T
            z = z + we * (E - E.T) + (S @ ws)[:, None] - (S @ ws)[None, :] + q - q.T
        return k * z
    for _ in range(args.steps):
        opt.zero_grad(); Z = table()
        l = (F.binary_cross_entropy_with_logits(Z[A, B], Y / 10, reduction="none") * W).sum() / W.sum()
        (l + args.lam * ((U ** 2).sum() + (V ** 2).sum()) / len(A)).backward(); opt.step(); sched.step()
    with torch.no_grad(): return (10 * torch.sigmoid(table())).cpu().numpy()

T = np.zeros((1026, 1026), np.float32)
for sd in range(args.seeds):
    t = fit(sd); T += t / args.seeds
    if args.val:
        e1 = np.sqrt(((t[a[va], b[va]] - y[va]) ** 2).mean()); e = np.sqrt(((T[a[va], b[va]] * args.seeds / (sd + 1) - y[va]) ** 2).mean())
        print(f"seed {sd} val rmse {e1:.4f} ensemble so far {e:.4f}", flush=True)
np.save(args.out, T)
if args.val: np.save(args.out.replace(".npy", "_valrows.npy"), np.where(va)[0])
