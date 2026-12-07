# re-rank a classifier's top candidates by fitting each candidate's real silhouette to the image
# templates: art and game-sprite alpha masks for every dex, pre-rendered over a pose grid
# usage: template_rerank.py probs.npz [split.npz]   evaluates on the split's held-out images
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from sprites import load_sources
dev = "cuda"
K = 10                                   # classifier candidates to re-rank
ANG = np.arange(-60, 61, 5)              # degrees
SCL = np.array([0.65, 0.75, 0.85, 0.95, 1.05, 1.15])

def standardize(x):  # zero mean, unit norm per row, so the score is a normalized correlation
    x = x - x.mean(-1, keepdim=True); return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)

def centroid_shift(m):  # m (n,1,32,32) darkness/alpha >= 0 -> translate so its centroid sits at the canvas centre
    n = len(m); ys, xs = torch.meshgrid(torch.linspace(-1, 1, 32, device=dev), torch.linspace(-1, 1, 32, device=dev), indexing="ij")
    w = m[:, 0].clamp(min=0) + 1e-6
    cy, cx = (w * ys).sum((1, 2)) / w.sum((1, 2)), (w * xs).sum((1, 2)) / w.sum((1, 2))
    th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = 1; th[:, 1, 1] = 1; th[:, 0, 2] = cx; th[:, 1, 2] = cy
    return F.grid_sample(m, F.affine_grid(th, m.shape, align_corners=False), align_corners=False)

def template_bank(source):
    # (1025, n_pose, 1024) standardized renders for one sprite source; rows for missing dex stay zero
    src, lab = load_sources((source,))
    alpha = src[:, :1]
    bank = torch.zeros(1025, 2 * len(ANG) * len(SCL), 1024, dtype=torch.half, device=dev)
    k = 0
    for flip in (1.0, -1.0):
        for a in ANG:
            for s in SCL:
                t = np.deg2rad(a); th = torch.tensor([[np.cos(t) / s * flip, -np.sin(t) / s, 0], [np.sin(t) / s * flip, np.cos(t) / s, 0]], device=dev, dtype=torch.float32)
                g = F.affine_grid(th[None].expand(len(alpha), 2, 3), (len(alpha), 1, 32, 32), align_corners=False)
                r = centroid_shift(F.grid_sample(alpha, g, align_corners=False))
                bank[lab, k] = standardize(F.avg_pool2d(r, 3, 1, 1).flatten(1)).half(); k += 1
    return bank

def image_vectors(raw):  # raw uint8 (n,32,32) -> standardized darkness vectors, centred like the templates
    x = raw.to(dev).float()[:, None] / 255
    d = (x.median() - x)                                  # dark silhouette on light background -> positive darkness
    d = F.avg_pool2d(torch.nn.functional.pad(d, (1, 1, 1, 1), mode="replicate"), 3, 1)  # soften speckle
    return standardize(centroid_shift(d).flatten(1)).half()

def score_candidates(vec, cand, banks):  # best pose correlation per candidate dex, max over sprite sources
    return torch.stack([torch.einsum("nkpd,nd->nkp", bk[cand], vec).float().amax(2) for bk in banks]).amax(0)

if __name__ == "__main__":
    c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
    mp = np.load("mapping.npz"); anon2dex = np.zeros(1026, int); anon2dex[mp["anon"]] = mp["dex"]
    P = np.load(sys.argv[1])["P"]
    img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
    lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
    held = np.isin(lab_img, np.load(sys.argv[2])["hold_img"]); hi, hy = lab_img[held], lab_id[held]
    banks = [template_bank("art"), template_bank("sprites")]; print("banks", tuple(banks[0].shape), flush=True)
    Ph = torch.tensor(P[hi][:, 1:].astype(np.float32)); pv, pc = Ph.topk(K, 1); pc = pc + 1   # anon ids
    S = []
    for k in range(0, len(hi), 48):
        v = image_vectors(imgs[hi[k:k + 48]])
        cand = torch.tensor(anon2dex[pc[k:k + 48].numpy()] - 1, device=dev)
        S.append(score_candidates(v, cand, banks).cpu())
    S = torch.cat(S)
    print(f"classifier top1 {(pc[:, 0].numpy() == hy).mean():.4f}  true id in top{K} {(pc.numpy() == hy[:, None]).any(1).mean():.4f}")
    print(f"template-only top1 among top{K}: {(pc.gather(1, S.argmax(1, keepdim=True))[:, 0].numpy() == hy).mean():.4f}")
    lp = torch.log(pv.clamp(min=1e-8))
    for beta in (5, 10, 20, 40, 80):
        comb = lp + beta * S
        print(f"beta {beta}: combined top1 {(pc.gather(1, comb.argmax(1, keepdim=True))[:, 0].numpy() == hy).mean():.4f}", flush=True)
