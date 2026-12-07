import pandas as pd, numpy as np, torch
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
dev="cuda"
a = torch.tensor(L.pokemon_id1.astype(int).values,device=dev); b = torch.tensor(L.pokemon_id2.astype(int).values,device=dev)
y = torch.tensor(L.result.values, dtype=torch.float32,device=dev)
g=torch.Generator().manual_seed(0); perm = torch.randperm(len(y),generator=g).to(dev); va = perm[:20000]; trn = perm[20000:]
def fit(K, mode, steps=6000, lam=0.0, seed=0):
    torch.manual_seed(seed)
    p = torch.zeros(1026, device=dev, requires_grad=True)
    T = (torch.randn(1026,K,device=dev)).requires_grad_()
    C = (0.5*torch.randn(K,K,device=dev)).requires_grad_()
    opt = torch.optim.Adam([p,T,C], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    def pred(i):
        t = torch.softmax(T,1) if mode=="soft" else torch.sigmoid(T)
        ta, tb = t[a[i]], t[b[i]]
        z = p[a[i]] - p[b[i]] + ((ta@C)*tb).sum(1) - ((tb@C)*ta).sum(1)
        return 10*torch.sigmoid(z)
    for s in range(steps):
        opt.zero_grad(); l=((pred(trn)-y[trn])**2).mean(); (l+lam*(C**2).mean()).backward(); opt.step(); sched.step()
    with torch.no_grad(): v=((pred(va)-y[va])**2).mean().sqrt().item()
    print(K, mode, "train", round(l.sqrt().item(),4), "val", round(v,4), flush=True)
for K in (18,24,32):
    for mode in ("sig","soft"): fit(K, mode)
