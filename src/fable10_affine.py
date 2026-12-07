# does the real generator use more than a similarity transform? fit the true species' masks to clean labeled images with
# (a) flip + rotation + uniform scale + shift and (b) a free 2x3 affine, by gradient ascent on the normalized correlation
# usage: fable10_affine.py MASKS.npz N OUT.png
import sys, numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import ndimage
from PIL import Image
torch.set_num_threads(10); torch.manual_seed(0); rs = np.random.RandomState(0); N = int(sys.argv[2]); dev = "cuda" if torch.cuda.is_available() else "cpu"
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]; ids = np.zeros(len(imgs), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; trust = np.load("trust.npz")["dex"]; mz = dict(np.load(sys.argv[1]))
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
li = np.where((ids > 0) & np.isin(dex[ids], trust))[0]; cand = rs.choice(li, 5 * N, replace=False); s = snr(imgs[cand].astype(np.float32)); pick = cand[s >= np.quantile(s, .8)][:N]
ANG = np.deg2rad(np.arange(-70, 71, 10)); K = len(ANG) * 2
g1 = torch.exp(-torch.arange(-2, 3).float() ** 2 / (2 * 0.6 ** 2)); g1 = (g1 / g1.sum()).to(dev)
def rend(m, th):  # m (B,1,64,64), th (B,2,3) -> (B,32,32) blurred
    al = F.avg_pool2d(F.grid_sample(m, F.affine_grid(th, (len(m), 1, 64, 64), align_corners=False), align_corners=False), 2)
    al = F.conv2d(F.pad(al, (2, 2, 0, 0), mode="replicate"), g1.view(1, 1, 1, 5)); return F.conv2d(F.pad(al, (0, 0, 2, 2), mode="replicate"), g1.view(1, 1, 5, 1))[:, 0]
def ncc(a, d): a = a - a.mean((1, 2), keepdim=True); return (a * d).sum((1, 2)) / (a.flatten(1).norm(dim=1) * d.flatten(1).norm(dim=1) + 1e-6)
def sim_theta(p, fl):  # p: ang, log size, tx, ty
    sc = torch.exp(-p[:, 1]); cos, sin = torch.cos(p[:, 0]) * sc, torch.sin(p[:, 0]) * sc
    return torch.stack([torch.stack([cos * fl, -sin, p[:, 2]], 1), torch.stack([sin * fl, cos, p[:, 3]], 1)], 1)
res = []; shown = []; extra = []
for n_, i in enumerate(pick):
    x = torch.tensor(ndimage.median_filter(imgs[i], 3).astype(np.float32), device=dev); d = x.flatten().quantile(0.9) - x; d = (d - d.mean())[None]
    ms = torch.tensor(mz["mask"][mz["dex0"] == dex[ids[i]] - 1], device=dev).float()[:, None] / 255; M = len(ms)
    m = ms.repeat_interleave(K, 0); fl = torch.tensor([1.0, -1.0], device=dev).repeat_interleave(len(ANG)).repeat(M)
    p = torch.zeros(M * K, 4, device=dev); p[:, 0] = torch.tensor(ANG, device=dev).float().repeat(2 * M); p[:, 1] = np.log(0.9); p.requires_grad_(True)
    opt = torch.optim.Adam([p], lr=0.03)
    for t in range(120):
        loss = -ncc(rend(m, sim_theta(p, fl)), d); opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad(): v = ncc(rend(m, sim_theta(p, fl)), d); b = v.argmax().item()
    th0 = sim_theta(p[b:b + 1].detach(), fl[b:b + 1]).clone(); mb = m[b:b + 1]; out = []
    for free in (False, True):  # refine the best start: similarity only, then free affine
        if free: th = th0.clone().requires_grad_(True); par = [th]
        else: q = p[b:b + 1].detach().clone().requires_grad_(True); par = [q]
        opt = torch.optim.Adam(par, lr=0.01)
        for t in range(200):
            loss = -ncc(rend(mb, th if free else sim_theta(q, fl[b:b + 1])), d); opt.zero_grad(); loss.sum().backward(); opt.step()
        with torch.no_grad(): r = rend(mb, th if free else sim_theta(q, fl[b:b + 1])); out.append((ncc(r, d).item(), r[0].cpu().numpy(), (th if free else sim_theta(q, fl[b:b + 1])).detach().cpu().numpy()[0]))
    A = out[1][2][:, :2]; sv = np.linalg.svd(A, compute_uv=False); U, S_, Vt = np.linalg.svd(A)
    # stretch direction in the mask frame: A maps output coords to mask coords, so columns of U are mask-frame axes
    res.append((out[0][0], out[1][0], sv[0] / sv[1], abs(U[0, 0]), abs(Vt[0, 0]), mz["source"][np.where(mz["dex0"] == dex[ids[i]] - 1)[0][b // K]], np.rad2deg(p[b, 0].item()), np.exp(p[b, 1].item())))
    shown.append((imgs[i], out[0][1], out[1][1]))
    mm = mz["mask"][np.where(mz["dex0"] == dex[ids[i]] - 1)[0][b // K]] > 127; ex = np.ptp(np.where(mm.any(0))[0]) + 1; ey = np.ptp(np.where(mm.any(1))[0]) + 1
    r0, r1 = A[0], A[1]; c0, c1 = A[:, 0], A[:, 1]  # A maps output coords to mask coords; rows orthogonal = stretch along the mask axes, columns orthogonal = along the image axes
    extra.append((1 / np.linalg.norm(r0), 1 / np.linalg.norm(r1), r0 @ r1 / np.linalg.norm(r0) / np.linalg.norm(r1), c0 @ c1 / np.linalg.norm(c0) / np.linalg.norm(c1), ex / ey))
    if n_ % 50 == 49: print(n_ + 1, "done", flush=True)
R = np.array(res); q = lambda v: np.round(np.quantile(v, [.05, .25, .5, .75, .95]), 3)
print("ncc similarity:", q(R[:, 0]), " ncc affine:", q(R[:, 1]), " gain:", q(R[:, 1] - R[:, 0]))
good = R[:, 0] > 0.85; print("good fits (sim ncc > 0.85): %d of %d" % (good.sum(), len(R)))
print("anisotropy (ratio of singular values of the fitted affine), good fits:", q(R[good, 2]))
print("stretch axis alignment |cos| with mask x-axis (good, ratio > 1.08):", q(R[good & (R[:, 2] > 1.08), 3]), "with image x-axis:", q(R[good & (R[:, 2] > 1.08), 4]), "n", (good & (R[:, 2] > 1.08)).sum())
print("best source counts:", np.bincount(R[:, 5].astype(int)), "by source median sim ncc:", [round(float(np.median(R[R[:, 5] == s, 0])), 3) for s in np.unique(R[:, 5])])
print("rotation deg:", q(R[good, 6]), "size:", q(R[good, 7]))
np.save(sys.argv[3].replace(".png", ".npy"), R); X = np.array(extra)[good]; np.save(sys.argv[3].replace(".png", "_x.npy"), np.array(extra))
lr = np.log(X[:, 0] / X[:, 1]); print("mask-frame scale sx:", q(X[:, 0]), "sy:", q(X[:, 1]), "log(sx/sy):", q(lr), "sd %.3f" % lr.std())
print("|cos| between rows (0 = stretch along mask axes):", q(np.abs(X[:, 2])), " between columns (0 = along image axes):", q(np.abs(X[:, 3])))
print("corr of log(sx/sy) with log(mask bbox w/h): %.3f; corr of log sx with log sy: %.3f; bbox w/h quantiles:" % (np.corrcoef(lr, np.log(X[:, 4]))[0, 1], np.corrcoef(np.log(X[:, 0]), np.log(X[:, 1]))[0, 1]), q(X[:, 4]))
sl = np.polyfit(np.log(X[:, 4]), lr, 1); print("fit log(sx/sy) = %.3f * log(w/h) + %.3f; residual sd %.3f" % (sl[0], sl[1], (lr - np.polyval(sl, np.log(X[:, 4]))).std()))
o = np.argsort(R[:, 0]); sel = list(o[:16]) + list(o[len(o) // 4:len(o) // 4 + 16]) + list(o[len(o) // 2:len(o) // 2 + 16]) + list(o[-16:])
def cell(k):
    im, a, b = shown[k]; nrm = lambda r: (1 - r / max(r.max(), 1e-6)) * 255; return np.concatenate([np.pad(v, 1, constant_values=128) for v in (im.astype(np.float32), nrm(a), nrm(b))], 0)
rows = [np.concatenate([cell(k) for k in sel[r * 16:(r + 1) * 16]], 1) for r in range(4)]; im = np.concatenate(rows, 0).clip(0, 255).astype(np.uint8)
Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST).save(sys.argv[3])
