# flexible fits on all labeled rows to find which type-effectiveness definition the labels use
# logit = s_a - s_b + g(ea) - g(eb), g free per effectiveness level
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
from realfeat import real_features
types, stats, chart = real_features()
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
d = pd.read_csv("data/train.csv", usecols=["pokemon_id1", "pokemon_id2", "result"]).dropna()
xi = d.pokemon_id1.values.astype(int); yi = d.pokemon_id2.values.astype(int)
A, B = dex[xi], dex[yi]; r = torch.tensor(d.result.values, dtype=torch.float32)
def e_t(t, dfn, mode):
    c1 = chart[t, types[dfn, 0]]; c2 = np.where(types[dfn, 1] > 0, chart[t, types[dfn, 1]], 1)
    v = c1 * c2 if mode != "def1" else c1
    return np.where(t > 0, v, np.nan)
def eff(att, dfn, mode):
    e1 = e_t(types[att, 0], dfn, mode); e2 = e_t(types[att, 1], dfn, mode)
    if mode in ("max", "def1"): return np.fmax(e1, e2)
    if mode == "type1": return e1
    if mode == "mean": return np.where(np.isnan(e2), e1, (e1 + np.nan_to_num(e2)) / 2)
    if mode == "prod": return e1 * np.where(np.isnan(e2), 1, e2)
    if mode == "min": return np.fmin(e1, e2)
def fit(fa, fb, steps=1500):
    lv = np.unique(np.r_[fa, fb]); ia = torch.tensor(np.searchsorted(lv, fa)); ib = torch.tensor(np.searchsorted(lv, fb))
    s = torch.zeros(1026, requires_grad=True); g = torch.zeros(len(lv), requires_grad=True)
    opt = torch.optim.Adam([s, g], lr=0.05); X = torch.tensor(xi); Y = torch.tensor(yi)
    for i in range(steps):
        opt.zero_grad(); p = 10 * torch.sigmoid(s[X] - s[Y] + g[ia] - g[ib]); loss = ((p - r) ** 2).mean(); loss.backward(); opt.step()
    return loss.sqrt().item(), dict(zip(lv.round(3).tolist(), (g - g[np.searchsorted(lv, 1.0)] if 1.0 in lv else g).detach().numpy().round(2).tolist()))
for mode in sys.argv[1:] or ["max", "type1", "mean", "prod", "min", "def1"]:
    ea, eb = eff(A, B, mode), eff(B, A, mode)
    print(mode, *fit(ea, eb), flush=True)
