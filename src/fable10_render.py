# renderer, third pass (fable10_notes.md): fable9_render plus what fable10 measured on real images. first addition: aspect jitter.
# renderer fitted to the real images, second pass (fable_notes.md rounds 7 and 8). render_silhouettes() is a drop-in replacement for
# sprites.render_silhouettes (same signature and return: images in [0, 1] of shape (n, 1, 32, 32), mask row indices)
# every range is in CFG so a check script can override one at a time
import numpy as np, torch, torch.nn.functional as F

CFG = dict(aspect=0.15,               # log-uniform stretch along the mask's own axes before rotation: real fits give log(sx/sy) sd 0.093
           rot=50.0,                  # degrees, uniform; real fits reach +-55 at the 1st and 99th percentile
           size=(0.72, 1.15), size_tail=0.08,   # object size relative to the frame; size_tail = share drawn from (size[1], 1.4)
           shift=0.42,                # centroid spread of real images (5th to 95th percentile 9.6 to 21.4 px)
           occ_p=0.4, occ_half=(1.5, 4.5), occ_on_sil=True,  # one small rectangle (sides 3 to 9 px) centred on a silhouette pixel
           bg=(0.715, 0.89), shade=0.14, shade_all=True,  # linear gradient over the whole image, about 12 gray levels across the frame
           contrast=(0.335, 0.61), fg=None, fg_noise=0.06,  # silhouette = background - contrast, and lighter as noise grows
           aa=True, blur_sigma=(0.4, 0.75),  # render at 64 px and average down, then gaussian blur on every image
           blur_p=1.0, noise=(0.038, 0.143), noise_pow=0.7,
           sp=(0.005, 0.025), pepper=25 / 255, salt=245 / 255)  # speck share per image, half dark (exactly 25) and half bright (exactly 245)

def render(masks, n, cfg=CFG, weights=None):
    dev = masks.device; r = lambda *s: torch.rand(*s, device=dev)
    j = torch.randint(0, len(masks), (n,), device=dev) if weights is None else torch.multinomial(weights, n, replacement=True)
    ang = (r(n) * 2 - 1) * np.deg2rad(cfg["rot"]); lo, hi = cfg["size"]
    size = torch.where(r(n) < cfg["size_tail"], hi + (1.4 - hi) * r(n), lo + (hi - lo) * r(n)); sc = 1 / size
    flip = torch.where(r(n) < 0.5, -1.0, 1.0); shift = (r(n, 2) - 0.5) * 2 * cfg["shift"]; cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    k = (r(n) * 2 - 1) * cfg.get("aspect", 0.0) / 2; ex, ey = torch.exp(-k), torch.exp(k)  # mask x stretched by exp(k), y by exp(-k)
    th = torch.stack([torch.stack([cos * flip * ex, -sin * ex, shift[:, 0]], 1), torch.stack([sin * flip * ey, cos * ey, shift[:, 1]], 1)], 1)
    al = F.avg_pool2d(F.grid_sample(masks[j], F.affine_grid(th, (n, 1, 64, 64), align_corners=False), align_corners=False), 2) if cfg.get("aa") else F.grid_sample(masks[j], F.affine_grid(th, (n, 1, 32, 32), align_corners=False), align_corners=False)
    yy, xx = torch.meshgrid(torch.arange(32, device=dev), torch.arange(32, device=dev), indexing="ij")
    if cfg["occ_p"] > 0:
        if cfg["occ_on_sil"]:
            p = torch.multinomial(al.flatten(1).clamp(min=0) + 1e-6, 1)[:, 0]; cy, cx = (p // 32)[:, None, None], (p % 32)[:, None, None]
        else: cy, cx = torch.randint(0, 32, (2, n, 1, 1), device=dev)
        a, b = cfg["occ_half"]; h = a + (b - a) * r(n, 1, 1); w = a + (b - a) * r(n, 1, 1)
        box = ((yy - cy).abs() < h) & ((xx - cx).abs() < w) & (r(n, 1, 1) < cfg["occ_p"]); al = al * (~box[:, None]).float()
    u = r(n, 1, 1, 1); gy, gx = (r(2, n, 1, 1, 1) - 0.5) * cfg["shade"]  # u: this image's noise level, 0 to 1
    grad = gy * (yy / 31 - 0.5) + gx * (xx / 31 - 0.5); both = cfg.get("shade_all", False)
    bg = cfg["bg"][0] + (cfg["bg"][1] - cfg["bg"][0]) * r(n, 1, 1, 1) + (0 if both else grad)
    bg0 = cfg["bg"][0] + (cfg["bg"][1] - cfg["bg"][0]) * r(n, 1, 1, 1); bg = bg0 + (0 if both else grad)
    if cfg.get("contrast"): fg = bg0 - (cfg["contrast"][0] + (cfg["contrast"][1] - cfg["contrast"][0]) * r(n, 1, 1, 1) - cfg["fg_noise"] * u)  # silhouette = background - contrast
    else: fg = cfg["fg"][0] + (cfg["fg"][1] - cfg["fg"][0]) * r(n, 1, 1, 1) + cfg["fg_noise"] * u
    img = bg * (1 - al) + fg * al + (grad if both else 0); blur = r(n) < cfg["blur_p"]
    if cfg.get("blur_sigma"):
        sg = cfg["blur_sigma"][0] + (cfg["blur_sigma"][1] - cfg["blur_sigma"][0]) * r(n, 1); k = torch.exp(-torch.arange(-3, 4, device=dev)[None, :] ** 2 / (2 * sg.clamp(min=0.05) ** 2)); k = k / k.sum(1, keepdim=True)
        b = F.conv2d(F.pad(img.transpose(0, 1), (3, 3, 0, 0), mode="replicate"), k[:, None, None, :], groups=n); b = F.conv2d(F.pad(b, (0, 0, 3, 3), mode="replicate"), k[:, None, :, None], groups=n).transpose(0, 1)
        img = torch.where(blur[:, None, None, None], b, img)
    else: img = torch.where(blur[:, None, None, None], F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, 1), img)
    img = (img + (cfg["noise"][0] + (cfg["noise"][1] - cfg["noise"][0]) * u ** cfg.get("noise_pow", 1.0)) * torch.randn_like(img)).clamp(0, 1)
    p = cfg["sp"][0] + (cfg["sp"][1] - cfg["sp"][0]) * r(n, 1, 1, 1); s = torch.rand_like(img)
    if cfg["pepper"] is None: img = torch.where(s > 1 - p, cfg["salt"], img)
    else: img = torch.where(s < p / 2, cfg["pepper"], torch.where(s > 1 - p / 2, cfg["salt"], img))
    return img, j

def render_silhouettes(masks, n, max_rot=None, weights=None):
    return render(masks, n, CFG if max_rot is None else dict(CFG, rot=float(np.rad2deg(max_rot))), weights)


# ---- empirical renderer (fable10_notes.md): every image takes its pose, blur, levels, shading, noise and speck counts TOGETHER from one
# real image's inverse-rendering fit (fable10_inv.py), because the real generator couples them: its noisy images are also the most
# rotated (up to +-90), most blurred (sigma up to 2 px), largest and lowest-contrast ones. table columns: see TCOLS
TCOLS = "rot sx sy tx ty blur bg contrast gx gy noise dark bright".split()
def make_table(inv_npz, out_npy):
    A = np.load(inv_npz); R = A["R"]; c = list(A["cols"]); g = lambda k: R[:, c.index(k)]
    T = np.stack([g("rot"), g("sx"), g("sy"), g("tx"), g("ty"), g("blur"), g("bg"), g("contrast"), g("gx"), g("gy"), g("noise"), g("dark"), g("specks") - g("dark")], 1).astype(np.float32)
    np.save(out_npy, T); return T

def render_emp(masks, n, table, weights=None, occ_p=0.4, occ_half=(1.5, 4.5), jitter=1.0, noise_scale=1.0):
    dev = masks.device; r = lambda *s: torch.rand(*s, device=dev); u = lambda *s: (torch.rand(*s, device=dev) * 2 - 1) * jitter
    j = torch.randint(0, len(masks), (n,), device=dev) if weights is None else torch.multinomial(weights, n, replacement=True)
    t = table[torch.randint(0, len(table), (n,), device=dev)]
    ang = torch.deg2rad(t[:, 0] + 3 * u(n)); ex, ey = 1 / (t[:, 1] * torch.exp(0.03 * u(n))), 1 / (t[:, 2] * torch.exp(0.03 * u(n))); tx, ty = t[:, 3] + 0.02 * u(n), t[:, 4] + 0.02 * u(n)
    flip = torch.where(r(n) < 0.5, -1.0, 1.0); cos, sin = torch.cos(ang), torch.sin(ang)
    th = torch.stack([torch.stack([cos * flip * ex, -sin * ex, tx], 1), torch.stack([sin * flip * ey, cos * ey, ty], 1)], 1)
    al = F.avg_pool2d(F.grid_sample(masks[j], F.affine_grid(th, (n, 1, 64, 64), align_corners=False), align_corners=False), 2)
    yy, xx = torch.meshgrid(torch.arange(32, device=dev), torch.arange(32, device=dev), indexing="ij")
    if occ_p > 0:
        p = torch.multinomial(al.flatten(1).clamp(min=0) + 1e-6, 1)[:, 0]; cy, cx = (p // 32)[:, None, None], (p % 32)[:, None, None]
        a, b = occ_half; h = a + (b - a) * r(n, 1, 1); w = a + (b - a) * r(n, 1, 1)
        box = ((yy - cy).abs() < h) & ((xx - cx).abs() < w) & (r(n, 1, 1) < occ_p); al = al * (~box[:, None]).float()
    v = lambda k: t[:, k].view(n, 1, 1, 1)
    img = (v(6) + 2 * u(n, 1, 1, 1) + v(8) * (xx / 31 - 0.5) + v(9) * (yy / 31 - 0.5) - (v(7) + 3 * u(n, 1, 1, 1)) * al) / 255
    sg = (t[:, 5] * torch.exp(0.05 * u(n)))[:, None]; k = torch.exp(-torch.arange(-4, 5, device=dev)[None, :] ** 2 / (2 * sg.clamp(min=0.05) ** 2)); k = k / k.sum(1, keepdim=True)
    b = F.conv2d(F.pad(img.transpose(0, 1), (4, 4, 0, 0), mode="replicate"), k[:, None, None, :], groups=n); img = F.conv2d(F.pad(b, (0, 0, 4, 4), mode="replicate"), k[:, None, :, None], groups=n).transpose(0, 1)
    img = (img + noise_scale * v(10) * (1 + 0.03 * u(n, 1, 1, 1)) / 255 * torch.randn_like(img)).clamp(0, 1)
    s = torch.rand_like(img); pd, pb = v(11) / 1024, v(12) / 1024
    img = torch.where(s < pd, 25 / 255, torch.where(s > 1 - pb, 245 / 255, img))
    return img, j


# ---- level renderer (fable10_notes.md): the real generator has difficulty levels that set every knob together. three levels, uniform
# ranges read from the inverse-rendering table of real images by noise decile (fable10_sev.py), checked by running the same estimator
# on these renders. units: degrees, mask-frame size, shift as in affine_grid, blur sigma in px, gray levels, speck counts per image
LV = [dict(p=0.11, rot=30, size=(0.70, 1.02), shift=0.33, blur=(0.25, 0.47), noise=(9.5, 16.0), contrast=(118, 162), specks=(2, 11), bright_off=2.0, occ_p=0.40, occ_half=(1.5, 2.6)),
      dict(p=0.34, rot=57, size=(0.74, 1.15), shift=0.50, blur=(0.30, 0.75), noise=(16.0, 25.0), contrast=(92, 150), specks=(7, 22), bright_off=2.0, occ_p=0.55, occ_half=(1.5, 4.0)),
      dict(p=0.55, rot=90, size=(0.76, 1.24), shift=0.60, blur=(0.40, 1.10), noise=(25.0, 37.0), contrast=(72, 125), specks=(15, 32), bright_off=3.0, occ_p=0.55, occ_half=(1.5, 4.5))]
LVC = dict(shift_pow=1.6,  # shift = range * sign(u) |u|^pow: real shifts sit nearer the centre than a uniform draw
           aspect=0.15, bg=(186, 221), grad=19.0, dark_share=0.4, occ_p=0.4, occ_half=(1.5, 4.5))

def render_lv(masks, n, weights=None, lv=LV, c=LVC):
    dev = masks.device; r = lambda *s: torch.rand(*s, device=dev)
    j = torch.randint(0, len(masks), (n,), device=dev) if weights is None else torch.multinomial(weights, n, replacement=True)
    L = torch.multinomial(torch.tensor([l["p"] for l in lv], device=dev), n, replacement=True)
    def rng(key):  # per-image uniform draw from its level's range
        lo = torch.tensor([l[key][0] for l in lv], device=dev, dtype=torch.float32)[L]; hi = torch.tensor([l[key][1] for l in lv], device=dev, dtype=torch.float32)[L]; return lo + (hi - lo) * r(n)
    top = lambda key: torch.tensor([float(l[key]) for l in lv], device=dev)[L]
    ang = torch.deg2rad((r(n) * 2 - 1) * top("rot")); size = rng("size"); k = (r(n) * 2 - 1) * c["aspect"] / 2; ex, ey = torch.exp(-k) / size, torch.exp(k) / size
    us = r(n, 2) * 2 - 1; sh = us.sign() * us.abs() ** c.get("shift_pow", 1.0) * top("shift")[:, None]; flip = torch.where(r(n) < 0.5, -1.0, 1.0); cos, sin = torch.cos(ang), torch.sin(ang)
    th = torch.stack([torch.stack([cos * flip * ex, -sin * ex, sh[:, 0]], 1), torch.stack([sin * flip * ey, cos * ey, sh[:, 1]], 1)], 1)
    al = F.avg_pool2d(F.grid_sample(masks[j], F.affine_grid(th, (n, 1, 64, 64), align_corners=False), align_corners=False), 2)
    yy, xx = torch.meshgrid(torch.arange(32, device=dev), torch.arange(32, device=dev), indexing="ij")
    if c["occ_p"] > 0:  # occlusion: a rectangle of background on the silhouette; rate and size per level (c["occ_p"] = 0 turns it off)
        p = torch.multinomial(al.flatten(1).clamp(min=0) + 1e-6, 1)[:, 0]; cy, cx = (p // 32)[:, None, None], (p % 32)[:, None, None]
        lvl = [{"occ_p": c["occ_p"], "occ_half": c["occ_half"], **l} for l in lv]; a = torch.tensor([l["occ_half"][0] for l in lvl], device=dev)[L].view(n, 1, 1); b = torch.tensor([l["occ_half"][1] for l in lvl], device=dev)[L].view(n, 1, 1)
        h = a + (b - a) * r(n, 1, 1); w = a + (b - a) * r(n, 1, 1); po = torch.tensor([l["occ_p"] for l in lvl], device=dev)[L].view(n, 1, 1)
        box = ((yy - cy).abs() < h) & ((xx - cx).abs() < w) & (r(n, 1, 1) < po); al = al * (~box[:, None]).float()
    v = lambda t: t.view(n, 1, 1, 1); bg = c["bg"][0] + (c["bg"][1] - c["bg"][0]) * r(n); gx, gy = (r(2, n) * 2 - 1) * c["grad"]
    img = (v(bg) + v(gx) * (xx / 31 - 0.5) + v(gy) * (yy / 31 - 0.5) - v(rng("contrast")) * al) / 255
    sg = rng("blur")[:, None]; kk = torch.exp(-torch.arange(-4, 5, device=dev)[None, :] ** 2 / (2 * sg ** 2)); kk = kk / kk.sum(1, keepdim=True)
    b = F.conv2d(F.pad(img.transpose(0, 1), (4, 4, 0, 0), mode="replicate"), kk[:, None, None, :], groups=n); img = F.conv2d(F.pad(b, (0, 0, 4, 4), mode="replicate"), kk[:, None, :, None], groups=n).transpose(0, 1)
    img = (img + v(rng("noise")) / 255 * torch.randn_like(img)).clamp(0, 1)
    # specks: dark (exactly 25) and bright (exactly 245). bright_off pixels per image already land on 245 by noise alone, so they are
    # taken off the bright count (fable10_ks.py: with them the renders had 14 pixels at 245 where real images have 10)
    nsp = rng("specks"); nd = v(nsp * c["dark_share"]) / 1024; nb = v((nsp * (1 - c["dark_share"]) - torch.tensor([l.get("bright_off", 0.0) for l in lv], device=dev)[L]).clamp(min=0)) / 1024; s = torch.rand_like(img)
    img = torch.where(s < nd, 25 / 255, torch.where(s > 1 - nb, 245 / 255, img))
    return img, j

def render_silhouettes_lv(masks, n, max_rot=None, weights=None):  # drop-in for sprites.render_silhouettes
    return render_lv(masks, n, weights)
