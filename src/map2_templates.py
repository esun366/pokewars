# builds a denoised canonical silhouette per anon id (full set and two random halves), cpu only
# usage: map2_templates.py shard nshard; output: map2_templates_<shard>.npz, ids shard+1::nshard filled, with full, half_a, half_b (1025,48,48) float32
import math, sys, time
import numpy as np, torch, torch.nn.functional as F

torch.set_num_threads(3)
K = "/home/eric/dev/kaggle/"
C, R0 = 48, 9.0  # canvas size and target radius of gyration
ANG = np.arange(0, 360, 10)


g3 = torch.tensor([0.25, 0.5, 0.25])
BLUR3 = (g3[:, None] * g3[None])[None, None]


def soft_masks(x):
    # x (n,32,32) uint8 -> soft foreground in [0,1]
    x = torch.from_numpy(x).float()
    p = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")
    med = F.unfold(p, 3).median(1).values.view(-1, 32, 32)
    sm = F.avg_pool2d(F.pad(med[:, None], (1, 1, 1, 1), mode="replicate"), 3, 1)[:, 0] * 0.5 + med * 0.5
    flat = sm.view(len(sm), -1)
    lo, hi = flat.quantile(0.07, 1), flat.quantile(0.82, 1)
    for _ in range(4):
        t = ((lo + hi) / 2)[:, None]
        m = flat < t
        lo = (flat * m).sum(1) / m.sum(1).clamp(min=1)
        hi = (flat * ~m).sum(1) / (~m).sum(1).clamp(min=1)
    con = (hi - lo).clamp(min=10)
    s = ((hi[:, None, None] - sm) / con[:, None, None] - 0.2) / 0.6
    # light mask keeps thin parts: only speckles replaced, then a small blur
    dev = (x - med).abs()
    noise = dev.flatten(1).median(1).values.clamp(min=1)
    xl = torch.where(dev > torch.maximum(con * 0.6, torch.tensor(40.0))[:, None, None], med, x)
    xl = F.conv2d(F.pad(xl[:, None], (1, 1, 1, 1), mode="replicate"), BLUR3)[:, 0]
    light = ((hi[:, None, None] - xl) / con[:, None, None] - 0.15) / 0.7
    return s.clamp(0, 1), light.clamp(0, 1), con / noise


def grid_for(cx, cy, scale, ang, flip, size_in, out=C):
    # sampling grid: output pixel -> input pixel = c + R(ang) * F * (p - centre) * scale
    n = len(cx)
    a = torch.as_tensor(ang, dtype=torch.float32) * math.pi / 180
    co, si = torch.cos(a), torch.sin(a)
    fx = torch.where(torch.as_tensor(flip), -1.0, 1.0)
    u = torch.arange(out, dtype=torch.float32) - (out - 1) / 2
    yy, xx = torch.meshgrid(u, u, indexing="ij")
    xx, yy = xx[None] * fx[:, None, None], yy[None]
    sx = (co[:, None, None] * xx - si[:, None, None] * yy) * scale[:, None, None] + cx[:, None, None]
    sy = (si[:, None, None] * xx + co[:, None, None] * yy) * scale[:, None, None] + cy[:, None, None]
    return torch.stack([(sx + 0.5) / size_in * 2 - 1, (sy + 0.5) / size_in * 2 - 1], -1)


def moments(s):
    n, h, w = s.shape
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    m0 = s.sum((1, 2)).clamp(min=1e-3)
    cx, cy = (s * xs).sum((1, 2)) / m0, (s * ys).sum((1, 2)) / m0
    r2 = (s * ((xs - cx[:, None, None]) ** 2 + (ys - cy[:, None, None]) ** 2)).sum((1, 2)) / m0
    return cx, cy, r2.sqrt().clamp(min=1.0)


def normalise(s):
    # moment-normalise soft masks onto the C x C canvas with radius R0
    cx, cy, r = moments(s)
    n = len(s)
    g = grid_for(cx, cy, r / R0, np.zeros(n), np.zeros(n, bool), s.shape[-1])
    return F.grid_sample(s[:, None], g, align_corners=False, padding_mode="zeros")[:, 0]


POSES = [(a, f) for f in (False, True) for a in ANG]


def pose_stack(x):
    # x (n,C,C) -> (n,P,C,C) rotated/flipped about the canvas centre
    n = len(x)
    P = len(POSES)
    c = torch.full((P,), (C - 1) / 2)
    g = grid_for(c, c, torch.ones(P), [a for a, _ in POSES], [f for _, f in POSES], C)
    xr = x[:, None].expand(n, P, C, C).reshape(n * P, 1, C, C)
    gr = g[None].expand(n, P, C, C, 2).reshape(n * P, C, C, 2)
    return F.grid_sample(xr, gr, align_corners=False).view(n, P, C, C)


SH = 4
IDX = torch.cat([torch.arange(0, SH + 1), torch.arange(C - SH, C)])


def prep(var):
    return var, torch.fft.rfft2(var), var.flatten(2).norm(dim=2).clamp(min=1e-6)


def best_align(pv, ref):
    # pv from prep((n,P,C,C)); best pose and circular shift within +-SH by normalised correlation
    var, vf, nv = pv
    n, P = var.shape[:2]
    cc = torch.fft.irfft2(vf.conj() * torch.fft.rfft2(ref), s=(C, C))  # cc[dy,dx] = sum ref(p) var(p - d)
    L = len(IDX)
    cc = cc[:, :, IDX][:, :, :, IDX] / nv[:, :, None, None] / ref.norm().clamp(min=1e-6)
    sc, k = cc.reshape(n, -1).max(1)
    pk, rem = k // (L * L), k % (L * L)
    dy, dx = IDX[rem // L], IDX[rem % L]
    out = torch.stack([torch.roll(var[i, pk[i]], (int(dy[i]), int(dx[i])), (0, 1)) for i in range(n)])
    return sc, out, pk, dy, dx


FINE = [(da, sc) for da in (-6, -3, 0, 3, 6) for sc in (0.92, 1.0, 1.08)]


def fine_stack(s, pk):
    # per image: around its coarse pose, small rotation and scale changes, resampled from the raw soft mask
    cx, cy, r = moments(s)
    n, V = len(s), len(FINE)
    ang = np.array([[POSES[int(p)][0] + da for da, _ in FINE] for p in pk]).ravel()
    flp = np.array([[POSES[int(p)][1]] * V for p in pk]).ravel()
    scl = torch.tensor([sc for _, sc in FINE] * n)
    rep = lambda t: t[:, None].expand(n, V).reshape(-1)
    g = grid_for(rep(cx), rep(cy), rep(r) / R0 * scl, ang, flp, s.shape[-1])
    src = s[:, None].expand(n, V, *s.shape[1:]).reshape(n * V, 1, *s.shape[1:])
    return F.grid_sample(src, g, align_corners=False).view(n, V, C, C)


def combine(sc, al, q):
    # drop poorly aligned and low contrast-to-noise images
    keep = (sc >= sc.quantile(0.25)) & (q >= q.quantile(0.25))
    ref = al[keep].median(0).values
    return normalise(ref[None])[0]


def build(imgs):
    s, light, q = soft_masks(imgs)
    x = normalise(s)
    pv = prep(pose_stack(x))
    n = len(x)
    # initial reference: a high quality image most consistent with a sample of others
    rng = np.random.default_rng(0)
    cons = torch.zeros(n)
    for j in rng.choice(n, min(n, 6), replace=False):
        cons += best_align(pv, x[j])[0]
    cons[q < q.median()] = -1
    ref = x[int(cons.argmax())]
    for it in range(2):
        sc, al, pk, _, _ = best_align(pv, ref)
        ref = combine(sc, al, q)
    for it in range(2):
        sc, al, pk, _, _ = best_align(pv, ref)
        fv = prep(fine_stack(s, pk))
        sc, al, vk, dy, dx = best_align(fv, ref)
        if it == 0:
            ref = combine(sc, al, q)
    # final template from the light masks under the same transforms
    lv = fine_stack(light, pk)
    al = torch.stack([torch.roll(lv[i, vk[i]], (int(dy[i]), int(dx[i])), (0, 1)) for i in range(n)])
    ref = combine(sc, al, q)
    return ref.numpy(), float(sc.mean())


def main():
    d = np.load(K + "cache.npz")
    idx = np.concatenate([d["tr1"], d["tr2"]]); ids = np.concatenate([d["id1"], d["id2"]])
    m = ids >= 0
    idx, ids = idx[m], ids[m]
    _, u = np.unique(idx, return_index=True)
    idx, ids = idx[u], ids[u]
    imgs = d["imgs"]
    rng = np.random.default_rng(int(sys.argv[1]) + 1)
    out = {k: np.zeros((1025, C, C), np.float32) for k in ("full", "half_a", "half_b")}
    fit = np.zeros((1025, 3), np.float32)
    count = np.zeros(1025, int)
    t0 = time.time()
    shard, nshard = int(sys.argv[1]), int(sys.argv[2])
    for a in range(1 + shard, 1026, nshard):
        sel = idx[ids == a]
        count[a - 1] = len(sel)
        perm = rng.permutation(len(sel))
        h = len(sel) // 2
        for j, (k, part) in enumerate((("full", sel), ("half_a", sel[perm[:h]]), ("half_b", sel[perm[h:]]))):
            out[k][a - 1], fit[a - 1, j] = build(imgs[np.sort(part)])
        if a % 50 < nshard:
            print(a, f"{time.time() - t0:.0f}s fit {fit[:a, 0].mean():.3f}", flush=True)
    np.savez(K + f"map2_templates_{shard}.npz", count=count, fit=fit, **out)


if __name__ == "__main__":
    main()
