# are test images near-duplicates (same pose, new noise) of labeled training images?
import numpy as np, torch, torch.nn.functional as F
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]).float()[:, None]
lab = c["id1"] >= 0
li = np.concatenate([c["tr1"][lab], c["tr2"][lab]]); lid = np.concatenate([c["id1"][lab], c["id2"][lab]])
li, k = np.unique(li, return_index=True); lid = lid[k]
def feat(ix):
    x = F.avg_pool2d(imgs[ix], 2).flatten(1)  # 16x16, averages away pixel noise
    x = x - x.mean(1, keepdim=True); return F.normalize(x, dim=1).cuda()
rng = np.random.RandomState(0)
probe = li[rng.choice(len(li), 2000, replace=False)]; probe_id = lid[np.searchsorted(li, probe)]
Fl = feat(li)
def nn(q, drop=None):
    tops, args = [], []
    for s0 in range(0, len(q), 200):
        sm = feat(q[s0:s0 + 200]) @ Fl.T
        if drop is not None: sm[torch.arange(len(sm)), torch.tensor(drop[s0:s0 + 200]).cuda()] = -9  # drop self
        v, a = sm.max(1); tops.append(v.cpu()); args.append(a.cpu())
    return torch.cat(tops), torch.cat(args).numpy()
top, arg = nn(probe, np.searchsorted(li, probe))
print("train->train nn: same id rate", (lid[arg] == probe_id).mean().round(4), "sim quantiles", np.quantile(top.cpu().numpy(), [.1, .5, .9]).round(3))
te = np.unique(np.concatenate([c["te1"], c["te2"]]))
tt, _ = nn(te[rng.choice(len(te), 2000, replace=False)])
print("test->train nn sim quantiles", np.quantile(tt.numpy(), [.1, .5, .9]).round(3))
print("test images", len(te), "test slots", 2 * len(c["te1"]))
