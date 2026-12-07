# 5-fold out-of-fold residuals of the baseline matchup model with true ids over all labeled rows,
# then: is identity sufficient (same-image vs same-id residual correlation), and where the residual lives
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from realfeat import real_features, effectiveness
torch.set_num_threads(5); out = sys.argv[1]
c = np.load("cache.npz"); lab = np.where(c["id1"] >= 0)[0]
a, b, y = c["id1"][lab], c["id2"][lab], c["y"][lab]; m1, m2 = c["tr1"][lab], c["tr2"][lab]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
types, stats, chart = real_features(); effr = effectiveness(types, chart); eff = np.log2(effr + 0.125)
E = torch.tensor(eff[np.ix_(dex, dex)], dtype=torch.float32); S = torch.tensor((stats[dex] - stats[1:].mean(0)) / stats[1:].std(0), dtype=torch.float32)
ps = np.load("pseudo_pairs_split.npz"); n = 1026
def fit(tr, seed=0, d=16, lam=10.0, steps=3000):
    torch.manual_seed(seed)
    A = torch.tensor(np.concatenate([a[tr], ps["a"]])); B = torch.tensor(np.concatenate([b[tr], ps["b"]])); Y = torch.tensor(np.concatenate([y[tr], ps["y"]])); W = torch.tensor(np.concatenate([np.ones(tr.sum(), np.float32), ps["w"]]))
    s = torch.zeros(n, requires_grad=True); U = (0.1 * torch.randn(n, d)).requires_grad_(); V = (0.1 * torch.randn(n, d)).requires_grad_()
    we = torch.zeros(1, requires_grad=True); ws = torch.zeros(6, requires_grad=True); Wq = torch.zeros(6, 6, requires_grad=True); k = torch.tensor(3.0, requires_grad=True)
    opt = torch.optim.Adam([s, U, V, we, ws, Wq, k], lr=0.03); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    def table():
        M = U @ V.T; q = S @ Wq @ S.T
        return k * (s[:, None] - s[None, :] + M - M.T + we * (E - E.T) + (S @ ws)[:, None] - (S @ ws)[None, :] + q - q.T)
    for _ in range(steps):
        opt.zero_grad(); l = (F.binary_cross_entropy_with_logits(table()[A, B], Y / 10, reduction="none") * W).sum() / W.sum()
        (l + lam * ((U ** 2).sum() + (V ** 2).sum()) / len(A)).backward(); opt.step(); sched.step()
    with torch.no_grad(): return (10 * torch.sigmoid(table())).numpy()
fold = np.random.RandomState(0).randint(0, 5, len(a)); pred = np.zeros(len(a), np.float32)
for f in range(5):
    T = fit(fold != f); pred[fold == f] = T[a[fold == f], b[fold == f]]
    print("fold", f, "rmse %.4f" % np.sqrt(((pred - y)[fold == f] ** 2).mean()), flush=True)
np.savez(out + "/oof.npz", pred=pred, fold=fold)
