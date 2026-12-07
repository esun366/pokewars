# bradley-terry fit (score = 10 sigmoid(s_a - s_b + c)) on all labeled rows, then type residuals
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
from realfeat import real_features
types, stats, chart = real_features()
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
d = pd.read_csv("data/train.csv", usecols=["pokemon_id1", "pokemon_id2", "result"]).dropna()
x = torch.tensor(d.pokemon_id1.values.astype(int)); y = torch.tensor(d.pokemon_id2.values.astype(int))
r = torch.tensor(d.result.values, dtype=torch.float32)
s = torch.zeros(1026, requires_grad=True); c = torch.zeros(1, requires_grad=True); k = torch.ones(1, requires_grad=True)
opt = torch.optim.Adam([s, c], lr=0.05)
for i in range(1500):
    opt.zero_grad(); p = 10 * torch.sigmoid(s[x] - s[y] + c); loss = ((p - r) ** 2).mean(); loss.backward(); opt.step()
print("BT rmse", loss.sqrt().item(), "first-mover bias c", c.item())
sv = s.detach().numpy(); D = dex
print("corr s vs bst", np.corrcoef(sv[1:], stats[D[1:]].sum(1))[0, 1])
# s regression on stats
X = np.c_[stats[D[1:]], np.ones(1025)]; w, *_ = np.linalg.lstsq(X, sv[1:], rcond=None)
print("s ~ stats weights (hp atk def spa spd spe const):", w.round(4), "R2", 1 - ((X @ w - sv[1:]) ** 2).mean() / sv[1:].var())
res = (r - p).detach().numpy(); A = D[x.numpy()]; B = D[y.numpy()]
# residual vs best type effectiveness a->b and b->a
def eff(att, dfn):
    e = lambda t: np.where(t > 0, chart[t, types[dfn, 0]] * np.where(types[dfn, 1] > 0, chart[t, types[dfn, 1]], 1), 0)
    return np.maximum(e(types[att, 0]), e(types[att, 1]))
ea, eb = eff(A, B), eff(B, A)
df = pd.DataFrame(dict(ea=ea, eb=eb, res=res))
print(df.groupby("ea").res.agg(["mean", "count"]).round(3)); print(df.groupby("eb").res.agg(["mean", "count"]).round(3))
np.save("sim_bt_s.npy", sv)
