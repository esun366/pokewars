# generative re-ranker test: for uncertain held-out images, fit every top-K candidate species' masks (continuous pose, aspect, blur)
# and compare the fit quality of the truth with the other candidates. usage: fable10_match.py SCRATCH N K [pmax_hi]
import sys, numpy as np, torch, torch.nn.functional as F
dev = "cuda"; torch.manual_seed(0); rs = np.random.RandomState(0); S, N, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); HI = float(sys.argv[4]) if len(sys.argv) > 4 else 0.9; MM = 6
E = np.load(S + "/ens6.npy"); h = np.load(S + "/hold.npz"); hi, hid = h["hi"], h["hid"]; P = E[hi].astype(np.float32); imgs = np.load("cache.npz")["imgs"]
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; mz = dict(np.load("fable10_masks.npz")); MK = torch.tensor(mz["mask"], device=dev).float() / 255
rows = {d: np.where(mz["dex0"] == d)[0] for d in range(1025)}
unc = np.where(P.max(1) < HI)[0]; pick = rs.choice(unc, min(N, len(unc)), replace=False); top = np.argsort(-P[pick], 1)[:, :K]
print("uncertain images (max prob < %.2f): %d of %d; classifier top-1 on them %.3f; truth in top-%d %.3f" % (HI, len(unc), len(P), (P[unc].argmax(1) == hid[unc]).mean(), K, (top == hid[pick][:, None]).any(1).mean()), flush=True)
ANG = torch.deg2rad(torch.arange(-90, 91, 15, device=dev).float()); KK = len(ANG) * 2
def blur(al, sg):
    k = torch.exp(-torch.arange(-3, 4, device=dev)[None, :] ** 2 / (2 * sg[:, None].clamp(min=0.05) ** 2)); k = k / k.sum(1, keepdim=True); n = len(al)
    b = F.conv2d(F.pad(al.transpose(0, 1), (3, 3, 0, 0), mode="replicate"), k[:, None, None, :], groups=n); return F.conv2d(F.pad(b, (0, 0, 3, 3), mode="replicate"), k[:, None, :, None], groups=n).transpose(0, 1)
def rend(m, p, fl, sg):
    ex, ey = torch.exp(-p[:, 1]), torch.exp(-p[:, 2]); cos, sin = torch.cos(p[:, 0]), torch.sin(p[:, 0])
    th = torch.stack([torch.stack([cos * fl * ex, -sin * ex, p[:, 3]], 1), torch.stack([sin * fl * ey, cos * ey, p[:, 4]], 1)], 1)
    return blur(F.avg_pool2d(F.grid_sample(m, F.affine_grid(th, (len(m), 1, 64, 64), align_corners=False), align_corners=False), 2), sg)[:, 0]
def ncc(a, d): a = a - a.mean((1, 2), keepdim=True); return (a * d).sum((1, 2)) / (a.flatten(1).norm(dim=1) * d.flatten(1).norm(dim=1) + 1e-6)
def clamp_(p):  # keep the pose inside the generator's range, so a wrong candidate cannot win with an impossible pose
    with torch.no_grad(): p[:, 0].clamp_(-1.62, 1.62); p[:, 1:3].clamp_(np.log(0.6), np.log(1.5)); p[:, 3:5].clamp_(-0.65, 0.65)
def fit(x, d0):  # x (B,32,32) float, d0 (B,) dex0 of the candidate -> best ncc (search stage), refined ncc, params
    B = len(x); speck = (x == 25) | (x == 245); med = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1).flatten(4).median(4).values[:, 0]; xc = torch.where(speck, med, x)
    d = xc.flatten(1).quantile(0.9, 1)[:, None, None] - xc; d = d - d.mean((1, 2), keepdim=True)
    mi = np.stack([np.resize(rows[dd][:MM], MM) for dd in d0]); m = MK[torch.tensor(mi, device=dev)]
    m = m[:, :, None].expand(B, MM, KK, 64, 64).reshape(B * MM * KK, 1, 64, 64); fl = torch.tensor([1.0, -1.0], device=dev).repeat_interleave(len(ANG)).repeat(B * MM)
    p = torch.zeros(B * MM * KK, 5, device=dev); p[:, 0] = ANG.repeat(2 * B * MM); p[:, 1:3] = np.log(0.9); p.requires_grad_(True); dd = d.repeat_interleave(MM * KK, 0); sg0 = torch.full((B * MM * KK,), 0.6, device=dev)
    opt = torch.optim.Adam([p], lr=0.03)
    for t in range(100):
        with torch.no_grad(): p[:, 2] = p[:, 1]
        loss = -ncc(rend(m, p, fl, sg0), dd); opt.zero_grad(); loss.sum().backward(); opt.step(); clamp_(p)
    with torch.no_grad(): p[:, 2] = p[:, 1]; v = ncc(rend(m, p, fl, sg0), dd).view(B, MM * KK); v1, b = v.max(1); b = b + torch.arange(B, device=dev) * MM * KK
    mb, flb = m[b], fl[b]; q = p[b].detach().clone().requires_grad_(True); ls = torch.full((B,), float(np.log(0.6)), device=dev, requires_grad=True); opt = torch.optim.Adam([q, ls], lr=0.01)
    for t in range(150):
        loss = -ncc(rend(mb, q, flb, torch.exp(ls)), d); opt.zero_grad(); loss.sum().backward(); opt.step(); clamp_(q)
        with torch.no_grad(): ls.clamp_(np.log(0.28), np.log(1.6)); dq = (q[:, 1] - q[:, 2]).clamp(-0.17, 0.17); mq = (q[:, 1] + q[:, 2]) / 2; q[:, 1] = mq + dq / 2; q[:, 2] = mq - dq / 2
    with torch.no_grad(): v2 = ncc(rend(mb, q, flb, torch.exp(ls)), d)
    return v1.cpu().numpy(), v2.cpu().numpy(), d.flatten(1).var(1).cpu().numpy()
if __name__ == "__main__":
    X = torch.tensor(imgs[hi[pick]], device=dev).float(); V1 = np.zeros((len(pick), K)); V2 = np.zeros((len(pick), K))
    for k0 in range(0, len(pick), 40):
        for j in range(K): V1[k0:k0 + 40, j], V2[k0:k0 + 40, j], _ = fit(X[k0:k0 + 40], dex[top[k0:k0 + 40, j]] - 1)
        print(k0 + 40, "done", flush=True)
    np.savez(S + "/match_test.npz", V1=V1, V2=V2, top=top, true=hid[pick], pick=pick, P=np.take_along_axis(P[pick], top, 1))
    tr = hid[pick]; has = (top == tr[:, None]).any(1); Pk = np.take_along_axis(P[pick], top, 1)
    print("classifier top-1 on the sample: %.3f (truth in top-%d: %.3f)" % ((top[:, 0] == tr).mean(), K, has.mean()))
    for nm, V in (("search ncc", V1), ("refined ncc", V2)):
        a = top[np.arange(len(top)), V.argmax(1)]; print("%s: matcher alone top-1 %.3f; on classifier errors with truth in top-K: fixed %d of %d; classifier-correct broken %d of %d" % (nm, (a == tr).mean(), ((a == tr) & (top[:, 0] != tr)).sum(), ((top[:, 0] != tr) & has).sum(), ((a != tr) & (top[:, 0] == tr)).sum(), (top[:, 0] == tr).sum()))
        half = np.arange(len(top)) % 2 == 0
        for lam in (50, 100, 200, 400, 800):
            sc = np.log(Pk + 1e-6) - lam * np.log(1 - np.clip(V, 0, 0.999) ** 2) / 2; a = top[np.arange(len(top)), sc.argmax(1)]; print("   blend lam %4d: top-1 %.3f (even half %.3f, odd half %.3f)" % (lam, (a == tr).mean(), (a == tr)[half].mean(), (a == tr)[~half].mean()))
