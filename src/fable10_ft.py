# screening fine-tune / training with mixed real + rendered batches; reports real held-out accuracy (form species apart) and fresh-render accuracy
# env: INIT weights ("" = scratch), MASKS npz, STEPS, BR real per batch, BS renders per batch, LR, LR0 (final), WIDTH, CORRUPT (prob. of renderer
#      occlusion + specks on real images), EVMASKS (masks for the render test set), NAME (save weights + held-out probs), SEED, WARM steps
import os, sys, time, copy, numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import ndimage
sys.path.insert(0, "src")
import fable10_render as fr, ast
from classify_net import make_net, norm, augment
E = lambda k, d: type(d)(os.environ.get(k, d)); dev = "cuda"; torch.backends.cudnn.benchmark = True
INIT, MASKS, STEPS, BR, BS, LR, LR0, WIDTH = E("INIT", ""), E("MASKS", "masks2.npz"), E("STEPS", 4000), E("BR", 256), E("BS", 256), E("LR", 0.01), E("LR0", 0.0003), E("WIDTH", 1.5)
CORRUPT, EVMASKS, NAME, SEED, WARM, EVERY = E("CORRUPT", 0.0), E("EVMASKS", MASKS), E("NAME", ""), E("SEED", 0), E("WARM", 0), E("EVERY", 1000)
CFG = dict(fr.CFG, **ast.literal_eval(os.environ.get("CFGX", "{}"))); ECFG = dict(fr.CFG, **ast.literal_eval(os.environ.get("ECFGX", "{'aspect': 0.0}"))); MASKW = E("MASKW", "")
torch.manual_seed(SEED); np.random.seed(SEED); print("cfgx", os.environ.get("CFGX"), MASKW); print("config", dict(INIT=INIT, MASKS=MASKS, STEPS=STEPS, BR=BR, BS=BS, LR=LR, WIDTH=WIDTH, CORRUPT=CORRUPT), flush=True)
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]).to(dev); lab = c["id1"] >= 0
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T; hold_img = np.load("split.npz")["hold_img"]; held = np.isin(lab_img, hold_img)
e = np.load(E("PSEUDO", "pseudo_r7.npz")); k = ~np.isin(e["img"], hold_img)
Xi = torch.tensor(np.concatenate([lab_img[~held], e["img"][k]]), device=dev); Xy = torch.tensor(np.concatenate([lab_id[~held], e["id"][k]]), device=dev)
hi, hid = lab_img[held], lab_id[held]
mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; a2d = np.zeros(1026, int); a2d[mp["anon"]] = mp["dex"]; trust = np.load("trust.npz")["dex"]
def masks(path):
    z = np.load(path); ok = np.isin(z["dex0"] + 1, trust); masks.ok = ok; return torch.tensor(z["mask"][ok], device=dev).float()[:, None] / 255, torch.tensor(d2a[z["dex0"][ok]], device=dev)
mk, my = masks(MASKS) if BS else (None, None); mw = torch.tensor(np.load(MASKW), device=dev)[torch.tensor(masks.ok, device=dev)] if MASKW and BS else None
pk = pd.read_csv("ext/pokemon.csv"); formsp = np.unique(pk[pk.id > 10000].species_id); isform = np.isin(a2d[hid], formsp)
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
s_real = snr(c["imgs"][hi].astype(np.float32)); q = np.quantile(s_real, np.linspace(0, 1, 11)); q[0], q[-1] = -1, 1e9; d_real = np.searchsorted(q, s_real, side="right") - 1
g = torch.Generator(device=dev); emk, emy = masks(EVMASKS); torch.manual_seed(123); ETABLE = E("ETABLE", ""); TABLE = E("TABLE", ""); OCCP = E("OCCP", 0.4); tab = torch.tensor(np.load(TABLE), device=dev) if TABLE else None
ex, ej = fr.render_lv(emk, 10000) if os.environ.get("ERENDER") == "lv" else fr.render_emp(emk, 10000, torch.tensor(np.load(ETABLE), device=dev), None, OCCP) if ETABLE else fr.render(emk, 10000, ECFG); ey = emy[ej].cpu().numpy(); ex = (ex * 255).round()
d_ren = np.searchsorted(q, snr(ex[:, 0].cpu().numpy()), side="right") - 1; torch.manual_seed(SEED)
LVT = [dict(l, p=float(q)) for l, q in zip(fr.LV, os.environ["LVP"].split(","))] if os.environ.get("LVP") else fr.LV  # LVP: level shares for training renders
net = make_net(1026, WIDTH).to(dev).to(memory_format=torch.channels_last)
if INIT: net.load_state_dict(torch.load(INIT, map_location=dev))
SUB = E("SUB", 0)  # SUB=1: one output per silhouette (plus one per species without a trusted mask); a real image's loss sums its species' outputs
if SUB:
    sp_of = torch.cat([my, torch.tensor([s for s in range(1026) if s not in set(my.tolist())], device=dev)]); C = len(sp_of); lin = net[-1]; cnt = torch.bincount(sp_of, minlength=1026).float()
    new = torch.nn.Linear(lin.in_features, C).to(dev)
    with torch.no_grad(): new.weight.copy_(lin.weight[sp_of]); new.bias.copy_(lin.bias[sp_of] - torch.log(cnt[sp_of]))
    net[-1] = new; S2C = torch.full((1026, C), float("-inf"), device=dev); S2C[sp_of, torch.arange(C, device=dev)] = 0.0; print("subclass head:", C, "outputs")
ema = copy.deepcopy(net).eval()
def probs(x255):
    out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(x255), 2048):
            x = norm(x255[k:k + 2048]).to(memory_format=torch.channels_last); pr = (F.softmax(ema(x).float(), 1) + F.softmax(ema(x.flip(3)).float(), 1)) / 2; out.append((torch.zeros(len(pr), 1026, device=dev).index_add_(1, sp_of, pr) if SUB else pr).cpu())
    return torch.cat(out).numpy()
fmt = lambda o, dd: " ".join("%.1f" % (100 * o[dd == k].mean()) for k in range(10))
def report(tag):
    P = probs(imgs[torch.tensor(hi, device=dev)][:, None]); ok = P.argmax(1) == hid; okr = probs(ex).argmax(1) == ey
    print(f"{tag} REAL top-1 {ok.mean():.4f} (form species {ok[isform].mean():.4f}, others {ok[~isform].mean():.4f}) deciles {fmt(ok, d_real)} | RENDER top-1 {okr.mean():.4f} deciles {fmt(okr, d_ren)}", flush=True); return P, ok
def corrupt(x255):  # the renderer's occlusion (a light rectangle on the silhouette) and exact-value specks, on real images
    n = len(x255); r = lambda *s: torch.rand(*s, device=dev); x = x255.float(); on = r(n, 1, 1) < CORRUPT
    bgv = x.flatten(1).quantile(0.85, 1)[:, None, None]; dark = (x[:, 0] < bgv - 40).float().flatten(1) + 1e-6
    p = torch.multinomial(dark, 1)[:, 0]; cy, cx = (p // 32)[:, None, None], (p % 32)[:, None, None]; yy, xx = torch.meshgrid(torch.arange(32, device=dev), torch.arange(32, device=dev), indexing="ij")
    h = 1.5 + 3 * r(n, 1, 1); w = 1.5 + 3 * r(n, 1, 1); box = ((yy - cy).abs() < h) & ((xx - cx).abs() < w) & on & (r(n, 1, 1) < 0.5)
    x = torch.where(box[:, None], bgv[:, None] + 12 * torch.randn_like(x), x)
    sp = r(n, 1, 1, 1) * 0.012; s = torch.rand_like(x); x = torch.where((s < sp / 2) & on[:, None], 25.0, torch.where((s > 1 - sp / 2) & on[:, None], 245.0, x)); return x.clamp(0, 255)
DEGRADE = E("DEGRADE", 0.0)  # chance that a real easy or medium image is pushed to the hard level (rotation, blur, contrast, noise, specks)
if DEGRADE:
    med3 = lambda x: F.pad(x, (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1).flatten(4).median(4).values
    nz = torch.cat([(imgs[k:k + 20000][:, None].float() - med3(imgs[k:k + 20000][:, None].float())).abs().flatten(1).mean(1) for k in range(0, len(imgs), 20000)])
    clean = nz < nz[Xi].quantile(0.45); print("degrade: clean share of the training images %.3f" % clean[Xi].float().mean().item())
    def degrade(x, on):  # x (n,1,32,32) in gray levels; on (n,) bool
        n = len(x); r = lambda *s: torch.rand(*s, device=dev); x0 = x; sp = (x == 25) | (x == 245); x = torch.where(sp, med3(x), x); bg = x.flatten(1).quantile(0.85, 1).view(n, 1, 1, 1)
        ang = torch.deg2rad((r(n) * 2 - 1) * 60); sc = 1 / (1.0 + 0.2 * r(n)); cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc; sh = (r(n, 2) * 2 - 1) * 0.2
        th = torch.stack([torch.stack([cos, -sin, sh[:, 0]], 1), torch.stack([sin, cos, sh[:, 1]], 1)], 1)
        y = F.grid_sample(x - bg, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
        sg = (0.3 + 0.7 * r(n, 1)); kk = torch.exp(-torch.arange(-4, 5, device=dev)[None, :] ** 2 / (2 * sg ** 2)); kk = kk / kk.sum(1, keepdim=True)
        b = F.conv2d(F.pad(y.transpose(0, 1), (4, 4, 0, 0), mode="replicate"), kk[:, None, None, :], groups=n); y = F.conv2d(F.pad(b, (0, 0, 4, 4), mode="replicate"), kk[:, None, :, None], groups=n).transpose(0, 1)
        y = bg + (0.55 + 0.35 * r(n, 1, 1, 1)) * y + (23 + 12 * r(n, 1, 1, 1)) * torch.randn_like(y); ns = (15 + 17 * r(n, 1, 1, 1)) / 1024; s = torch.rand_like(y)
        y = torch.where(s < ns * 0.4, 25.0, torch.where(s > 1 - ns * 0.6, 245.0, y.clamp(0, 255))); return torch.where(on.view(n, 1, 1, 1), y, x0)
P0, ok0 = report("start")
opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=5e-4)
lr_at = lambda t: LR * (t + 1) / WARM if t < WARM else LR0 + (LR - LR0) * 0.5 * (1 + np.cos(np.pi * (t - WARM) / max(1, STEPS - WARM)))
def ema_update(d=0.999):
    with torch.no_grad():
        for a, b in zip(ema.parameters(), net.parameters()): a.lerp_(b, 1 - d)
        for a, b in zip(ema.buffers(), net.buffers()): a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)
net.train(); t0 = time.time()
for t in range(STEPS):
    for gp in opt.param_groups: gp["lr"] = lr_at(t)
    xs, ys = [], []
    if BR:
        j = torch.randint(0, len(Xi), (BR,), device=dev); x = imgs[Xi[j]][:, None]
        if CORRUPT: x = corrupt(x)
        if DEGRADE: x = degrade(x.float(), clean[Xi[j]] & (torch.rand(BR, device=dev) < DEGRADE))
        xs.append(augment(norm(x), E("ROT", 30.0), 0.08, False, False)); ys.append(Xy[j])
    if BS:
        xr, k2 = fr.render_lv(mk, BS, mw, LVT) if os.environ.get("RENDER") == "lv" else fr.render_emp(mk, BS, tab, mw, OCCP) if TABLE else fr.render(mk, BS, CFG, mw); xs.append(norm(xr * 255)); ys.append(my[k2])
    x = torch.cat(xs).to(memory_format=torch.channels_last); y = torch.cat(ys)
    with torch.autocast("cuda", torch.bfloat16): out = net(x)
    if SUB:  # real images: -log of the summed probability of the species' outputs; renders: the exact silhouette
        lp = F.log_softmax(out.float(), 1); loss = -(torch.logsumexp(lp[:BR] + S2C[y[:BR]], 1).sum() + lp[BR:].gather(1, k2[:, None]).sum()) / len(y)
    else: loss = F.cross_entropy(out.float(), y)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); ema_update()
    if (t + 1) % EVERY == 0 or t + 1 == STEPS: P, ok = report(f"step {t + 1} loss {loss.item():.3f} {time.time() - t0:.0f}s")
print("vs start: fixed %d broke %d" % ((ok & ~ok0).sum(), (~ok & ok0).sum()))
if NAME: torch.save(ema.state_dict(), f"fable10_{NAME}.pt"); np.savez(f"fable10_{NAME}_hold.npz", P=P.astype(np.float16), hi=hi, hid=hid)
