# tests how much of the score real types and stats explain, given mapping.npz (anon id -> dex)
# logit = g(a, b) - g(b, a), g an mlp on directional features; no per-id free parameters
import sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "src")
from realfeat import real_features, effectiveness
dev = "cuda"
mp = np.load(sys.argv[1] if len(sys.argv) > 1 else "mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
types, stats, chart = real_features(); eff = effectiveness(types, chart)
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
a = dex[L.pokemon_id1.astype(int).values]; b = dex[L.pokemon_id2.astype(int).values]; y = L.result.values

onehot = np.zeros((1026, 19), np.float32); onehot[np.arange(1026), types[:, 0]] = 1; onehot[np.arange(1026), types[:, 1]] += 1
st = (stats - stats[1:].mean(0)) / stats[1:].std(0)
def feats(p, q):
    return np.concatenate([st[p], st[q], onehot[p], onehot[q], np.log2(eff[p, q] + 0.125)[:, None], np.log2(eff[q, p] + 0.125)[:, None]], 1).astype(np.float32)
Xab, Xba = torch.tensor(feats(a, b), device=dev), torch.tensor(feats(b, a), device=dev)
yt = torch.tensor(y, dtype=torch.float32, device=dev)
n = len(y); g = np.random.RandomState(0).permutation(n); va, trn = g[:20000], g[20000:]

net = nn.Sequential(nn.Linear(Xab.shape[1], 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1)).to(dev)
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
STEPS = 8000; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
logit = lambda i: (net(Xab[i]) - net(Xba[i])).squeeze(1)
for s in range(STEPS):
    i = torch.tensor(np.random.choice(trn, 8192), device=dev)
    l = F.binary_cross_entropy_with_logits(logit(i), yt[i] / 10)
    opt.zero_grad(); l.backward(); opt.step(); sched.step()
    if s % 2000 == 1999 or s == STEPS - 1:
        with torch.no_grad():
            vi = torch.tensor(va, device=dev); p = 10 * torch.sigmoid(logit(vi))
            print(f"step {s+1} val rmse {((p - yt[vi]) ** 2).mean().sqrt().item():.4f}", flush=True)
