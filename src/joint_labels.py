# identities for unlabeled training images from every battle they appear in: each row's observed score
# reweights candidate pairs through the matchup table; an image's evidence is multiplied across its rows
# usage: joint_labels.py T.npy probsA.npz:w,... out.npz [min_prob]   (labels test images too, from probs alone)
import sys, numpy as np, torch
sys.path.insert(0, "src")
from predict import dev
K = 20
c = np.load("cache.npz"); T = torch.tensor(np.load(sys.argv[1]), device=dev).float()
P = 0
for part in sys.argv[2].split(","):
    f, w = part.rsplit(":", 1); P = P + np.load(f)["P"].astype(np.float32) * float(w)
P = P ** 2; P /= P.sum(1, keepdims=True)
thr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.95
u = np.where(c["id1"] < 0)[0]; r1, r2, y = c["tr1"][u], c["tr2"][u], c["y"][u]
imgs_u = np.unique(np.concatenate([r1, r2])); pos = {v: k for k, v in enumerate(imgs_u)}
Pu = torch.tensor(P[imgs_u][:, 1:]); pv, pc = Pu.topk(K, 1); pc = pc + 1                  # candidates per image
logpost = torch.log(pv.clamp(min=1e-12)).to(dev)                                       # starts at the classifier prior
lab = c["id1"] >= 0
seen = torch.zeros(1026, 1026, dtype=torch.bool, device=dev); seen[c["id1"][lab], c["id2"][lab]] = True
ia, ib = torch.tensor([pos[v] for v in r1], device=dev), torch.tensor([pos[v] for v in r2], device=dev)
pv, pc = pv.to(dev), pc.to(dev); yt = torch.tensor(y, device=dev)
for k in range(0, len(u), 8192):
    a, b = ia[k:k + 8192], ib[k:k + 8192]
    A, B = pc[a][:, :, None].expand(-1, K, K), pc[b][:, None, :].expand(-1, K, K)
    t = T[A, B]
    # score error is smaller near 0 and 10 than near 5 (residuals 0.09 at the ends vs 0.35 mid)
    sig = 0.15 + 0.6 * (1 - ((t - 5).abs() / 5)) ** 2
    lik = torch.exp(-(t - yt[k:k + 8192, None, None]) ** 2 / (2 * sig ** 2)) / sig
    lik = lik * ((A < B) & ~seen[A, B])
    joint = pv[a][:, :, None] * pv[b][:, None, :] * lik
    joint = joint / joint.sum((1, 2), keepdim=True).clamp(min=1e-30)
    ma, mb = joint.sum(2), joint.sum(1)                                                 # this row's marginals
    # message = marginal divided by the prior, so the classifier prior is counted once per image
    logpost.index_add_(0, a, torch.log(ma.clamp(min=1e-12)) - torch.log(pv[a].clamp(min=1e-12)))
    logpost.index_add_(0, b, torch.log(mb.clamp(min=1e-12)) - torch.log(pv[b].clamp(min=1e-12)))
post = torch.softmax(logpost, 1)
# every id has exactly 67 unlabeled training images: rescale columns toward that count (sinkhorn-style)
for _ in range(20):
    cnt = torch.zeros(1026, device=dev).index_add_(0, pc.flatten(), post.flatten())
    post = post * (67 / cnt.clamp(min=1e-6))[pc] ** 0.5; post = post / post.sum(1, keepdim=True)
conf, arg = post.max(1)
ids_u = pc.gather(1, arg[:, None])[:, 0].cpu().numpy(); conf = conf.cpu().numpy()
keep = conf >= thr
print(f"unlabeled train images {len(imgs_u)}: kept {keep.sum()} at joint prob >= {thr}; changed vs classifier argmax: {(ids_u != pc[:, 0].cpu().numpy()).mean():.4f}")
# test images from their row's pair posterior (a < b, pair unseen in train), not from the image alone
from predict import pair_posterior
P_t = torch.tensor(P[:, 1:]); te_img, te_id, te_cf = [], [], []
for k in range(0, len(c["te1"]), 4096):
    a, b = c["te1"][k:k + 4096], c["te2"][k:k + 4096]
    v1, i1 = P_t[a].topk(K, 1); v2, i2 = P_t[b].topk(K, 1)
    w, A, B = pair_posterior(v1, i1 + 1, v2, i2 + 1, seen)
    for img, m, ids in ((a, w.sum(2), i1), (b, w.sum(1), i2)):
        cf, j = m.max(1); te_img.append(img); te_id.append((ids.to(dev).gather(1, j[:, None])[:, 0] + 1).cpu().numpy()); te_cf.append(cf.cpu().numpy())
te, ti, tc = np.concatenate(te_img), np.concatenate(te_id), np.concatenate(te_cf); kt = tc >= thr
print(f"test images {len(te)}: kept {kt.sum()} from pair posteriors >= {thr}")
np.savez(sys.argv[3], img=np.concatenate([imgs_u[keep], te[kt]]), id=np.concatenate([ids_u[keep], ti[kt]]))
