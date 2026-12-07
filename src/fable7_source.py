# which pokeapi source does each real image come from? for clean held-out images, match the TRUE species' mask from
# every local source folder (pose search as fable2_match.py) and see whether the 3 sources in masks.npz cover them
import sys, os, time, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
from PIL import Image
torch.set_num_threads(6); NQ = int(sys.argv[1]) if len(sys.argv) > 1 else 400
c = np.load("cache.npz"); lab = c["id1"] >= 0; imgs = c["imgs"]; ids = np.zeros(len(imgs), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
hold = np.load("split.npz")["hold_img"]; mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]; trust = np.load("trust.npz")["dex"]
VAR = ("art", "v_home", "sprites", "v_back", "v_showdown", "v_showdown_back", "v_bw", "v_xy", "v_plat", "v_em")
def mask(d, i):
    for ext in ("png", "gif"):
        p = f"ext/{d}/{i}.{ext}"
        if os.path.exists(p) and os.path.getsize(p):
            a = Image.open(p).convert("RGBA").split()[3]; bb = a.getbbox()
            if bb is None: return None
            a = a.crop(bb); w, h = a.size; m = max(w, h); sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2)); return torch.tensor(np.array(sq.resize((64, 64), Image.LANCZOS))).float() / 255
    return None
im = imgs[hold].astype(np.float32); med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); snr = (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
rs = np.random.RandomState(0); ok = (snr >= np.quantile(snr, .7)) & np.isin(dex[ids[hold]], trust); qi = rs.choice(np.where(ok)[0], NQ, replace=False)
ANG = np.deg2rad(np.arange(-48, 49, 6)); SZ = np.arange(0.55, 1.26, 0.07)
TH = torch.tensor(np.array([[[2 / s * np.cos(t) * fl, -2 / s * np.sin(t), 0], [2 / s * np.sin(t) * fl, 2 / s * np.cos(t), 0]] for fl in (1, -1) for t in ANG for s in SZ]), dtype=torch.float32)
NP_ = len(TH); GRID = F.affine_grid(TH, (NP_, 1, 64, 64), align_corners=False); box = torch.zeros(64, 64); box[16:48, 16:48] = 1; FB = torch.fft.rfft2(box).conj()
def dark(raw):
    x = torch.tensor(raw).float().flatten() / 255; x = x.clamp(x.quantile(0.02), x.quantile(0.98)); d = x.median() - x; return (d - d.mean()).view(32, 32)
def best(raw, m):
    x = dark(raw); x64 = torch.zeros(64, 64); x64[16:48, 16:48] = x; FX = torch.fft.rfft2(x64).conj(); m = F.avg_pool2d(m[None, None], 3, 1, 1)
    t = F.grid_sample(m.expand(NP_, 1, 64, 64), GRID, align_corners=False)[:, 0]; Ft = torch.fft.rfft2(t)
    C = torch.fft.irfft2(Ft * FX, s=(64, 64)); St = torch.fft.irfft2(Ft * FB, s=(64, 64)); St2 = torch.fft.irfft2(torch.fft.rfft2(t * t) * FB, s=(64, 64)); var = (St2 - St ** 2 / 1024).clamp(min=1e-6)
    return torch.where((St >= 0.6 * t.sum((1, 2), keepdim=True)) & (var > 1), C / (x.norm() * var.sqrt()), torch.full_like(C, -1.0)).max().item()
sc = np.full((NQ, len(VAR)), np.nan); t0 = time.time()
for k, i in enumerate(qi):
    for v, d in enumerate(VAR):
        m = mask(d, dex[ids[hold[i]]])
        if m is not None: sc[k, v] = best(imgs[hold[i]], m)
    if k in (10, 100): print(k, "%.0fs" % (time.time() - t0), flush=True)
np.save(sys.argv[2] + "/source_scores.npy", sc) if len(sys.argv) > 2 else None
b3 = np.nanmax(sc[:, :3], 1); ball = np.nanmax(sc, 1); win = np.nanargmax(sc, 1)
print("clean held-out images %d, true species' masks only" % NQ); print("best source per image:", {VAR[v]: round(float((win == v).mean()), 3) for v in range(len(VAR))})
print("best of the 3 sources in masks.npz: ncc quantiles 5/25/50/75/95 %s" % np.round(np.quantile(b3, [.05, .25, .5, .75, .95]), 3)); print("best of all 10 sources:               %s" % np.round(np.quantile(ball, [.05, .25, .5, .75, .95]), 3))
print("images where another source beats the 3 by > 0.05: %.3f; by > 0.10: %.3f" % ((ball - b3 > 0.05).mean(), (ball - b3 > 0.10).mean()))
print("among the 3: winner shares", np.round(np.bincount(np.nanargmax(sc[:, :3], 1), minlength=3) / NQ, 3), "| images whose best-of-3 ncc is under 0.75: %.3f" % (b3 < 0.75).mean())
for v in range(3, len(VAR)):
    m = win == v
    if m.sum() >= 5: print("  when %s wins (n=%d): its ncc median %.3f against best-of-3 median %.3f" % (VAR[v], m.sum(), np.nanmedian(sc[m, v]), np.median(b3[m])))
