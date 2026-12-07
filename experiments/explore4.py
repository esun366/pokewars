import pandas as pd, numpy as np, torch, sys
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
dev="cuda"
a = torch.tensor(L.pokemon_id1.astype(int).values,device=dev); b = torch.tensor(L.pokemon_id2.astype(int).values,device=dev)
y = torch.tensor(L.result.values, dtype=torch.float32,device=dev)
g=torch.Generator().manual_seed(0); perm = torch.randperm(len(y),generator=g).to(dev); va = perm[:20000]; trn = perm[20000:]
def fit(dim, lam, steps=4000):
    torch.manual_seed(0)
    s = torch.zeros(1026, device=dev, requires_grad=True)
    U = (0.1*torch.randn(1026,dim,device=dev)).requires_grad_(); V = (0.1*torch.randn(1026,dim,device=dev)).requires_grad_()
    opt = torch.optim.Adam([s,U,V], lr=0.03)
    pred = lambda i: 10*torch.sigmoid(s[a[i]]-s[b[i]] + (U[a[i]]*V[b[i]]).sum(1) - (U[b[i]]*V[a[i]]).sum(1))
    for t in range(steps):
        opt.zero_grad(); l=((pred(trn)-y[trn])**2).mean(); (l + lam*((U**2).sum()+(V**2).sum())/len(trn)).backward(); opt.step()
    with torch.no_grad(): print(dim, lam, "train", round(l.sqrt().item(),4), "val", round(((pred(va)-y[va])**2).mean().sqrt().item(),4), flush=True)
for dim in (8,16,32):
    for lam in (0,10,100):
        fit(dim, lam)
