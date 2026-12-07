# renderer fitted to the real images, second pass (fable_notes.md rounds 7 and 8). render_silhouettes() is a drop-in replacement for
# sprites.render_silhouettes (same signature and return: images in [0, 1] of shape (n, 1, 32, 32), mask row indices)
# every range is in CFG so a check script can override one at a time
import numpy as np, torch, torch.nn.functional as F

CFG = dict(rot=50.0,                  # degrees, uniform; real fits reach +-55 at the 1st and 99th percentile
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
    th = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1), torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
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
