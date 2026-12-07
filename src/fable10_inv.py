# inverse rendering with the TRUE species: fit pose (flip, rotation, sx, sy, shift), blur, levels, shading and noise of each image
# against its species' masks, on real labeled images or on renders (same estimator on both, so biases cancel in the comparison)
# usage: fable10_inv.py real|render N OUT.npz [cfg overrides for render]
import sys, ast, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
import fable10_render as fr
dev = "cuda"; torch.manual_seed(0); rs = np.random.RandomState(0); MODE, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]; MM = 6
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]; ids = np.zeros(len(imgs), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; trust = np.load("trust.npz")["dex"]; mz = dict(np.load("fable10_masks.npz"))
nm = np.bincount(mz["dex0"], minlength=1025); okdex = np.where((nm <= MM) & np.isin(np.arange(1025) + 1, trust))[0]  # species with at most MM masks
rows = {d: np.where(mz["dex0"] == d)[0] for d in okdex}; MK = torch.tensor(mz["mask"], device=dev).float() / 255
if MODE == "real":
    hold = np.load("split.npz")["hold_img"]; li = np.where((ids > 0) & np.isin(dex[ids] - 1, okdex) & ~np.isin(np.arange(len(imgs)), hold))[0]; pick = rs.choice(li, N, replace=False)
    X = torch.tensor(imgs[pick], device=dev).float(); D0 = dex[ids[pick]] - 1; truth = None
else:
    cfg = dict(fr.CFG, **(ast.literal_eval(sys.argv[4]) if len(sys.argv) > 4 else {})); sel = np.where(np.isin(mz["dex0"], okdex))[0]; w = 1.0 / nm[mz["dex0"][sel]]
    wt = torch.tensor(w, device=dev).float()
    xs, j = fr.render_lv(MK[sel][:, None], N, wt) if MODE == "lv" else fr.render_emp(MK[sel][:, None], N, torch.tensor(np.load(sys.argv[5]), device=dev), wt) if MODE == "emp" else fr.render(MK[sel][:, None], N, cfg, wt); X = (xs[:, 0] * 255).round(); D0 = mz["dex0"][sel][j.cpu().numpy()]; pick = sel[j.cpu().numpy()]
ANG = torch.deg2rad(torch.arange(-90, 91, 15, device=dev).float()); K = len(ANG) * 2
def blur(al, sg):  # al (B,1,32,32), sg (B,)
    k = torch.exp(-torch.arange(-3, 4, device=dev)[None, :] ** 2 / (2 * sg[:, None].clamp(min=0.05) ** 2)); k = k / k.sum(1, keepdim=True); n = len(al)
    b = F.conv2d(F.pad(al.transpose(0, 1), (3, 3, 0, 0), mode="replicate"), k[:, None, None, :], groups=n); return F.conv2d(F.pad(b, (0, 0, 3, 3), mode="replicate"), k[:, None, :, None], groups=n).transpose(0, 1)
def rend(m, p, fl, sg):  # p: ang, log sx, log sy, tx, ty
    ex, ey = torch.exp(-p[:, 1]), torch.exp(-p[:, 2]); cos, sin = torch.cos(p[:, 0]), torch.sin(p[:, 0])
    th = torch.stack([torch.stack([cos * fl * ex, -sin * ex, p[:, 3]], 1), torch.stack([sin * fl * ey, cos * ey, p[:, 4]], 1)], 1)
    return blur(F.avg_pool2d(F.grid_sample(m, F.affine_grid(th, (len(m), 1, 64, 64), align_corners=False), align_corners=False), 2), sg)[:, 0]
def ncc(a, d): a = a - a.mean((1, 2), keepdim=True); return (a * d).sum((1, 2)) / (a.flatten(1).norm(dim=1) * d.flatten(1).norm(dim=1) + 1e-6)
yy, xx = torch.meshgrid(torch.linspace(-.5, .5, 32, device=dev), torch.linspace(-.5, .5, 32, device=dev), indexing="ij"); res = []
for k0 in range(0, N, 48):
    x = X[k0:k0 + 48]; B = len(x); speck = (x == 25) | (x == 245)
    med = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1).flatten(4).median(4).values[:, 0]; xc = torch.where(speck, med, x)
    d = xc.flatten(1).quantile(0.9, 1)[:, None, None] - xc; d = d - d.mean((1, 2), keepdim=True)
    mi = np.stack([np.resize(rows[dd], MM) for dd in D0[k0:k0 + B]]); m = MK[torch.tensor(mi, device=dev)]  # (B,MM,64,64); short lists repeat
    m = m[:, :, None].expand(B, MM, K, 64, 64).reshape(B * MM * K, 1, 64, 64); fl = torch.tensor([1.0, -1.0], device=dev).repeat_interleave(len(ANG)).repeat(B * MM)
    p = torch.zeros(B * MM * K, 5, device=dev); p[:, 0] = ANG.repeat(2 * B * MM); p[:, 1:3] = np.log(0.9); p.requires_grad_(True); dd = d.repeat_interleave(MM * K, 0); sg0 = torch.full((B * MM * K,), 0.6, device=dev)
    opt = torch.optim.Adam([p], lr=0.03)
    for t in range(100):
        with torch.no_grad(): p[:, 2] = p[:, 1]  # uniform scale in the search stage
        loss = -ncc(rend(m, p, fl, sg0), dd); opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad(): p[:, 2] = p[:, 1]; v = ncc(rend(m, p, fl, sg0), dd).view(B, MM * K); b = v.argmax(1) + torch.arange(B, device=dev) * MM * K
    mb, flb = m[b], fl[b]; q = p[b].detach().clone().requires_grad_(True); ls = torch.full((B,), float(np.log(0.6)), device=dev, requires_grad=True); opt = torch.optim.Adam([q, ls], lr=0.01)
    for t in range(200):
        loss = -ncc(rend(mb, q, flb, torch.exp(ls)), d); opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        a = rend(mb, q, flb, torch.exp(ls)); v2 = ncc(a, d); a0 = rend(mb, q, flb, torch.full((B,), 0.05, device=dev))  # a0: unblurred coverage
        # robust levels: x = b0 + gx X + gy Y - c a, on pixels that are not specks; two passes, the second without bright outliers inside the silhouette
        wgt = (~speck).float()
        for it in range(2):
            Dm = torch.stack([torch.ones_like(a), xx.expand_as(a), yy.expand_as(a), -a], 3).flatten(1, 2) * wgt.flatten(1)[:, :, None]; sol = torch.linalg.lstsq(Dm, (x * wgt).flatten(1)[:, :, None]).solution[:, :, 0]
            fit = sol[:, 0, None, None] + sol[:, 1, None, None] * xx + sol[:, 2, None, None] * yy - sol[:, 3, None, None] * a; r = x - fit
            sd = (r.abs() * wgt).flatten(1).sum(1) / wgt.flatten(1).sum(1) * 1.2533; occ = (r > 0.5 * sol[:, 3, None, None]) & (a0 > 0.9) & (r > 2.5 * sd[:, None, None])
            occs = F.avg_pool2d(occ.float()[:, None], 3, 1, 1)[:, 0] > 0.6; wgt = (~speck).float() * (~F.max_pool2d(occs.float()[:, None], 3, 1, 1)[:, 0].bool()).float()
        inside = (a0 > 0.9).float().flatten(1).sum(1).clamp(min=1); occ_n = occs.float().flatten(1).sum(1)
        oy = (occs.any(2).float().sum(1)); ox = (occs.any(1).float().sum(1)); infr = a0.flatten(1).sum(1)
        full = F.avg_pool2d(F.grid_sample(mb, F.affine_grid(torch.stack([torch.stack([torch.cos(q[:, 0]) * flb * torch.exp(-q[:, 1]) / 2, -torch.sin(q[:, 0]) * torch.exp(-q[:, 1]) / 2, q[:, 3]], 1), torch.stack([torch.sin(q[:, 0]) * flb * torch.exp(-q[:, 2]) / 2, torch.cos(q[:, 0]) * torch.exp(-q[:, 2]) / 2, q[:, 4]], 1)], 1), (B, 1, 64, 64), align_corners=False), align_corners=False), 2)[:, 0].flatten(1).sum(1) * 4
        occ_lv = (r * occs.float()).flatten(1).sum(1) / occ_n.clamp(min=1) / sol[:, 3].clamp(min=1)  # occluder level, 1 = background
        # occlusion test that survives heavy noise: the mean residual over a k x k window that lies inside the silhouette, in units of
        # the contrast (0 = silhouette, 1 = background level); max over positions
        rin = (r / sol[:, 3, None, None].clamp(min=20)) * (a0 > 0.9); ins = (a0 > 0.9).float(); ow = []
        for kw in (3, 5, 7):
            sm = F.avg_pool2d(rin[:, None], kw, 1)[:, 0]; cnt = F.avg_pool2d(ins[:, None], kw, 1)[:, 0]; ow.append(torch.where(cnt > 0.85, sm, torch.full_like(sm, -1.0)).flatten(1).max(1).values)
        o = torch.stack([v2, torch.rad2deg(q[:, 0]), torch.exp(q[:, 1]), torch.exp(q[:, 2]), q[:, 3], q[:, 4], torch.exp(ls), sol[:, 0], sol[:, 3], sol[:, 1], sol[:, 2], sd, speck.float().flatten(1).sum(1) - 0, (x == 25).float().flatten(1).sum(1), occ_n, oy, ox, inside, infr / full.clamp(min=1), occ_lv, flb, (b % (MM * K) // K).float(), ow[0], ow[1], ow[2]], 1)
    res.append(o.cpu().numpy())
    if (k0 // 48) % 10 == 9: print(k0 + 48, "done", flush=True)
R = np.concatenate(res); cols = "ncc rot sx sy tx ty blur bg contrast gx gy noise specks dark occ_n occ_h occ_w inside inframe occ_lv flip mask occ3 occ5 occ7".split()
np.savez(OUT, R=R, cols=cols, pick=pick, dex0=D0); q = lambda v: " ".join("%7.3f" % t for t in np.quantile(v, [.01, .05, .25, .5, .75, .95, .99]))
print(MODE, "n", len(R), "quantiles 1/5/25/50/75/95/99")
for i, cn in enumerate(cols[:20]): print("  %-9s %s" % (cn, q(R[:, i])))
print("  log(sx/sy) sd %.3f; occluded (>= 6 px) share %.3f" % (np.log(R[:, 2] / R[:, 3]).std(), (R[:, 14] >= 6).mean()))
