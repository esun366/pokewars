import pandas as pd, numpy as np, torch, torch.nn as nn
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
dev="cuda"
a = torch.tensor(L.pokemon_id1.astype(int).values,device=dev); b = torch.tensor(L.pokemon_id2.astype(int).values,device=dev)
y = torch.tensor(L.result.values, dtype=torch.float32,device=dev)
g=torch.Generator().manual_seed(0); perm = torch.randperm(len(y),generator=g).to(dev); va = perm[:20000]; trn = perm[20000:]
class M(nn.Module):
    def __init__(s, d, anti):
        super().__init__(); s.anti=anti
        s.E = nn.Embedding(1026, d); s.f = nn.Sequential(nn.Linear(2*d,512), nn.GELU(), nn.Linear(512,512), nn.GELU(), nn.Linear(512,1))
    def g(s,i,j): return s.f(torch.cat([s.E(i),s.E(j)],1)).squeeze(1)
    def forward(s,i,j):
        z = s.g(i,j) - s.g(j,i) if s.anti else s.g(i,j)
        return 10*torch.sigmoid(z)
for d,anti,wd in [(16,False,1e-4),(16,True,1e-4),(32,True,1e-4),(32,False,1e-4)]:
    torch.manual_seed(0); m = M(d,anti).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=wd)
    best=9
    for ep in range(60):
        p = trn[torch.randperm(len(trn),device=dev)]
        for k in range(0,len(p),4096):
            i=p[k:k+4096]; opt.zero_grad(); l=((m(a[i],b[i])-y[i])**2).mean(); l.backward(); opt.step()
        with torch.no_grad(): v=((m(a[va],b[va])-y[va])**2).mean().sqrt().item(); best=min(best,v)
    print(d,"anti" if anti else "free", "last val", round(v,4), "best", round(best,4), flush=True)
