import pandas as pd, numpy as np, torch, torch.nn.functional as F
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
dev="cuda"
a = torch.tensor(L.pokemon_id1.astype(int).values,device=dev); b = torch.tensor(L.pokemon_id2.astype(int).values,device=dev)
y = torch.tensor(L.result.values, dtype=torch.float32,device=dev)
# antisymmetry check: per id, mean score as first vs 10 - mean score as second
s1 = torch.zeros(1026,device=dev).index_add_(0,a,y)/torch.bincount(a,minlength=1026).clamp(min=1)
s2 = torch.zeros(1026,device=dev).index_add_(0,b,y)/torch.bincount(b,minlength=1026).clamp(min=1)
print("corr(mean as first, 10 - mean as second)", np.corrcoef(s1[1:].cpu(), 10-s2[1:].cpu())[0,1].round(4))
g=torch.Generator().manual_seed(0); perm = torch.randperm(len(y),generator=g).to(dev); va = perm[:20000]; trn = perm[20000:]
def fit(dim, lam, anti=True, loss="bce", steps=4000, seed=0):
    torch.manual_seed(seed)
    s = torch.zeros(1026, device=dev, requires_grad=True); t = torch.zeros(1026, device=dev, requires_grad=True)
    U = (0.1*torch.randn(1026,dim,device=dev)).requires_grad_(); V = (0.1*torch.randn(1026,dim,device=dev)).requires_grad_()
    k = torch.tensor(3.0, device=dev, requires_grad=True)
    opt = torch.optim.Adam([s,t,U,V,k], lr=0.03)
    def logit(i):
        if anti: z = s[a[i]]-s[b[i]] + (U[a[i]]*V[b[i]]).sum(1) - (U[b[i]]*V[a[i]]).sum(1)
        else: z = s[a[i]]+t[b[i]] + (U[a[i]]*V[b[i]]).sum(1)
        return k*z
    for _ in range(steps):
        opt.zero_grad(); z = logit(trn)
        l = F.binary_cross_entropy_with_logits(z, y[trn]/10) if loss=="bce" else ((10*torch.sigmoid(z)-y[trn])**2).mean()
        (l + lam*((U**2).sum()+(V**2).sum())/len(trn)).backward(); opt.step()
    with torch.no_grad():
        p = 10*torch.sigmoid(logit(va)); e = p-y[va]
        tr_r = ((10*torch.sigmoid(logit(trn))-y[trn])**2).mean().sqrt().item()
    return tr_r, e
for anti in (True, False):
    tr_r, e = fit(16, 10, anti, "mse"); print("anti" if anti else "free", "mse lam10 train", round(tr_r,4), "val", round(e.pow(2).mean().sqrt().item(),4), flush=True)
for loss in ("mse","bce"):
    for lam in (2,5,10,20):
        tr_r, e = fit(16, lam, True, loss)
        print(loss, lam, "train", round(tr_r,4), "val", round(e.pow(2).mean().sqrt().item(),4), "share of MSE from |err|>5:", round((e.pow(2)*(e.abs()>5)).sum().item()/e.pow(2).sum().item(),3), flush=True)
