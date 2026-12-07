import pandas as pd, numpy as np, torch
tr = pd.read_csv("data/train.csv")
lab = tr.pokemon_id1.notna()
limg = set(tr[lab].noisy_image1)|set(tr[lab].noisy_image2)
U = tr[~lab]
print("unlabeled-row images seen in labeled rows", pd.concat([U.noisy_image1,U.noisy_image2]).isin(limg).mean())
L = tr[lab]; a = torch.tensor(L.pokemon_id1.astype(int).values); b = torch.tensor(L.pokemon_id2.astype(int).values)
y = torch.tensor(L.result.values, dtype=torch.float32)
perm = torch.randperm(len(y)); va = perm[:20000]; trn = perm[20000:]
def fit(kind, dim=0, steps=3000):
    torch.manual_seed(0)
    s = torch.zeros(1026, requires_grad=True); P=[s]
    if dim:
        U_ = (0.1*torch.randn(1026,dim)).requires_grad_(); V_ = (0.1*torch.randn(1026,dim)).requires_grad_(); P += [U_,V_]
    k = torch.tensor(1.0, requires_grad=True); P.append(k)
    opt = torch.optim.Adam(P, lr=0.05)
    def pred(i):
        z = s[a[i]] - s[b[i]]
        if dim: z = z + (U_[a[i]]*V_[b[i]]).sum(1) - (U_[b[i]]*V_[a[i]]).sum(1)
        return 10*torch.sigmoid(k*z)
    for t in range(steps):
        opt.zero_grad(); l = ((pred(trn)-y[trn])**2).mean(); l.backward(); opt.step()
    with torch.no_grad(): print(kind, dim, "train rmse", l.sqrt().item(), "val rmse", ((pred(va)-y[va])**2).mean().sqrt().item())
fit("BT strength only")
for d in (2,4,8): fit("BT + antisym bilinear", d)
