# what drives the battle score: interpretable fits on real stats and types (cpu only)
import sys, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from realfeat import real_features, effectiveness
torch.manual_seed(0)
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
types, stats, chart = real_features(); eff = effectiveness(types, chart)
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
a = dex[L.pokemon_id1.astype(int).values]; b = dex[L.pokemon_id2.astype(int).values]; y = L.result.values / 10
names = ["hp", "atk", "def", "spa", "spd", "spe"]
print(f"mean score {10 * y.mean():.3f} (5 = no first-slot advantage)")

def feats(p, q):
    sp, sq = stats[p], stats[q]
    f = {f"d_{n}": (sp[:, i] - sq[:, i]) / 50 for i, n in enumerate(names)}
    f["type_adv_mine"] = np.log2(eff[p, q] + 0.125)            # my best type vs them
    f["type_adv_theirs"] = -np.log2(eff[q, p] + 0.125)          # their best type vs me
    f["faster"] = np.sign(sp[:, 5] - sq[:, 5])
    f["phys_edge"] = np.log(sp[:, 1] / sq[:, 2])                # my attack over their defense
    f["spec_edge"] = np.log(sp[:, 3] / sq[:, 4])
    f["best_edge"] = np.maximum(f["phys_edge"], f["spec_edge"])
    f["their_best_edge"] = -np.maximum(np.log(sq[:, 1] / sp[:, 2]), np.log(sq[:, 3] / sp[:, 4]))
    f["d_total"] = (sp.sum(1) - sq.sum(1)) / 100
    return pd.DataFrame(f)

X = feats(a, b); cols = list(X.columns)
Xt = torch.tensor(X.values, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
n = len(y); idx = np.random.RandomState(0).permutation(n); va, trn = idx[:20000], idx[20000:]

def fit(use):
    ci = [cols.index(c) for c in use]
    w = torch.zeros(len(ci), requires_grad=True); b0 = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b0], max_iter=200)
    def closure():
        opt.zero_grad(); l = F.binary_cross_entropy_with_logits(Xt[trn][:, ci] @ w + b0, yt[trn]); l.backward(); return l
    opt.step(closure)
    with torch.no_grad():
        p = torch.sigmoid(Xt[va][:, ci] @ w + b0)
        r = 10 * ((p - yt[va]) ** 2).mean().sqrt().item()
    return r, dict(zip(use, w.detach().numpy().round(3)))

for name, use in [("stat total only", ["d_total"]),
                  ("six stat differences", [f"d_{n}" for n in names]),
                  ("type advantage only", ["type_adv_mine", "type_adv_theirs"]),
                  ("stats + types", [f"d_{n}" for n in names] + ["type_adv_mine", "type_adv_theirs"]),
                  ("+ speed order + attack edges", [f"d_{n}" for n in names] + ["type_adv_mine", "type_adv_theirs", "faster", "best_edge", "their_best_edge"])]:
    r, w = fit(use)
    print(f"\n{name}: val rmse {r:.3f}")
    print("  weights:", w)

# how the score moves with the stat-total gap, and with type advantage at an even stat total
gap = X["d_total"].values * 100
for lo, hi in [(-600, -200), (-200, -100), (-100, -50), (-50, 0), (0, 50), (50, 100), (100, 200), (200, 600)]:
    m = (gap >= lo) & (gap < hi); print(f"stat total gap {lo:5d}..{hi:4d}: mean score {10 * y[m].mean():.2f}  (n={m.sum()})")
even = np.abs(gap) < 30
adv = (X["type_adv_mine"] + X["type_adv_theirs"]).values
for lo, hi in [(-9, -2), (-2, -0.5), (-0.5, 0.5), (0.5, 2), (2, 9)]:
    m = even & (adv >= lo) & (adv < hi); print(f"even stats, net type advantage {lo:+}..{hi:+}: mean score {10 * y[m].mean():.2f} (n={m.sum()})")
