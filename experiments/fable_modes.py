# how many silhouette modes does one id have? cluster an id's images by pose-searched correlation,
# average each cluster, and draw the cluster means beside the pokeapi sources for the mapped species
# usage: fable_modes.py SCRATCHDIR id [id ...]
import sys, os, numpy as np, torch, torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from PIL import Image
torch.set_num_threads(10); S = sys.argv[1]; ids = [int(x) for x in sys.argv[2:]]
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]
img_id = -np.ones(len(imgs), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
ANG = np.deg2rad(np.arange(-90, 91, 10)); SCL = np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4])
TH = torch.tensor(np.array([[[np.cos(t) / s * f, -np.sin(t) / s, 0], [np.sin(t) / s * f, np.cos(t) / s, 0]] for f in (1, -1) for t in ANG for s in SCL]), dtype=torch.float32)
NP_ = len(TH); GRID = F.affine_grid(TH, (NP_, 1, 32, 32), align_corners=False)
def dark(raw):
    x = torch.tensor(raw).float().flatten(1) / 255; lo, hi = x.quantile(0.02, 1, keepdim=True), x.quantile(0.98, 1, keepdim=True)
    x = torch.minimum(torch.maximum(x, lo), hi); return (x.median(1, keepdim=True).values - x).view(-1, 1, 32, 32)
def warp_all(d):
    n = len(d); return F.grid_sample(d.expand(n, NP_, 32, 32).reshape(n * NP_, 1, 32, 32), GRID.repeat(n, 1, 1, 1), align_corners=False).view(n, NP_, 32, 32)
def zn(x):
    x = x - x.mean((-1, -2), keepdim=True); return x / x.flatten(-2).norm(dim=-1).clamp(min=1e-6)[..., None, None]
def align(w, ref):
    cc = torch.fft.irfft2(torch.fft.rfft2(w) * torch.fft.rfft2(ref).conj(), s=(32, 32)); v, ix = cc.flatten(1).max(1); p = ix // 1024; sy = (ix % 1024) // 32; sx = ix % 32
    best = w[torch.arange(len(w)), p]; r = torch.arange(32)
    return v, best[torch.arange(len(w))[:, None, None], (r[None, :, None] + sy[:, None, None]) % 32, (r[None, None, :] + sx[:, None, None]) % 32]
rows = []
for j in ids:
    idx = np.where(img_id == j)[0]; d = dark(imgs[idx]); sm = F.avg_pool2d(d, 3, 1, 1); w = zn(warp_all(sm)); z0 = zn(sm[:, 0]); n = len(idx)
    Fw = torch.fft.rfft2(w); Fz = torch.fft.rfft2(z0).conj(); A = torch.zeros(n, n)
    for k in range(n): A[:, k] = torch.fft.irfft2(Fw * Fz[k], s=(32, 32)).flatten(1).amax(1)
    A = torch.maximum(A, A.T).numpy(); np.fill_diagonal(A, 1); D = 1 - A; Z = linkage(D[np.triu_indices(n, 1)], "average")
    off = A[np.triu_indices(n, 1)]; print("id %d (dex %d): n=%d pairwise aligned ncc quantiles 5/25/50/75/95: %s" % (j, dex[j], n, np.round(np.quantile(off, [.05, .25, .5, .75, .95]), 3)))
    for K in (2, 3, 4, 6, 8):
        cl = fcluster(Z, K, "maxclust"); same = cl[:, None] == cl[None, :]; iu = np.triu_indices(n, 1)
        print("  K=%d sizes %s within ncc %.3f between %.3f" % (K, sorted(np.bincount(cl)[1:].tolist(), reverse=True), A[iu][same[iu]].mean(), A[iu][~same[iu]].mean() if (~same[iu]).any() else 0))
    cl = fcluster(Z, 6, "maxclust"); tiles = []
    for k in np.argsort(-np.bincount(cl))[:6]:
        m = np.where(cl == k)[0]
        if len(m) < 3: tiles.append(np.zeros((32, 32))); continue
        med = m[A[np.ix_(m, m)].sum(1).argmax()]; ref = z0[med]
        for it in range(2):
            v, al = align(w[m], ref); ref = zn(al.mean(0))
        t = ref.numpy(); tiles.append((t - t.min()) / (t.max() - t.min() + 1e-9))
    for vdir in ("art", "sprites", "v_back", "v_home", "v_showdown", "v_showdown_back", "v_bw", "v_xy", "v_usum", "v_plat", "v_em"):
        t = np.zeros((32, 32))
        for ext in ("png", "gif"):
            p = "ext/%s/%d.%s" % (vdir, dex[j], ext)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                im = Image.open(p).convert("RGBA"); im = im.crop(im.getbbox()); wd, h = im.size; s = max(wd, h); sq = Image.new("RGBA", (s, s)); sq.paste(im, ((s - wd) // 2, (s - h) // 2))
                t = np.pad(np.array(sq.resize((24, 24), Image.LANCZOS))[..., 3] / 255.0, 4); break
        tiles.append(t)
    rows.append(np.concatenate([np.pad(t, 1, constant_values=0.5) for t in tiles], 1))
im = (np.concatenate(rows, 0) * 255).astype(np.uint8); Image.fromarray(im).resize((im.shape[1] * 4, im.shape[0] * 4), Image.NEAREST).save(S + "/modes.png")
