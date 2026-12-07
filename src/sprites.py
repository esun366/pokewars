# real pokemon silhouettes (pokeapi art and sprites) and a renderer that mimics the noisy dataset images
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
dev = "cuda"

def _load(path):
    im = Image.open(path).convert("RGBA"); bb = im.getbbox(); im = im.crop(bb)
    w, h = im.size; s = max(w, h); sq = Image.new("RGBA", (s, s)); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.array(sq.resize((64, 64), Image.LANCZOS)).astype(np.float32) / 255
    gray = (a[..., :3] @ [0.299, 0.587, 0.114]); return np.stack([a[..., 3], gray]).astype(np.float32)

import os
VARIANTS = ("art", "sprites", "v_back", "v_home", "v_showdown", "v_showdown_back", "v_bw", "v_xy", "v_usum", "v_plat", "v_em")

def load_sources(dirs=("art", "sprites")):
    # alpha and gray (n, 2, 64, 64) for every sprite file found, with label = dex - 1
    # each folder covers different generations, so missing files are skipped; gifs give their first frame
    out, lab = [], []
    for d in dirs:
        for i in range(1, 1026):
            for ext in ("png", "gif"):
                p = f"ext/{d}/{i}.{ext}"
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    out.append(_load(p)); lab.append(i - 1); break
    return torch.tensor(np.stack(out)).to(dev), torch.tensor(lab, device=dev)

def load_masks(path="masks.npz"):
    # solid alpha silhouettes of the three sources the organizers' attribution names (see src/make_masks.py)
    z = np.load(path)
    return torch.tensor(z["mask"], device=dev).float()[:, None] / 255, torch.tensor(z["dex0"], device=dev)

def render_silhouettes(masks, n, max_rot=np.pi / 4, weights=None):
    # the organizers' listed recipe: mirroring, rotation, scaling, cropping, bounded occlusion,
    # background shading, blur, contrast changes, noise, 32x32 grayscale; returns images in [0, 1] and row indices
    # weights: optional per-mask sampling weight (e.g. more renders of species the classifier gets wrong)
    j = torch.randint(0, len(masks), (n,), device=dev) if weights is None else torch.multinomial(weights, n, replacement=True)
    a = masks[j]
    ang = (torch.rand(n, device=dev) * 2 - 1) * max_rot
    sc = 1 / (0.65 + 0.5 * torch.rand(n, device=dev))
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    shift = (torch.rand(n, 2, device=dev) - 0.5) * 0.5          # large shifts crop part of the silhouette off-canvas
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    th = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1), torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    al = F.grid_sample(a, F.affine_grid(th, (n, 1, 32, 32), align_corners=False), align_corners=False)
    # bounded occlusion: a box of background over part of the silhouette, in about a third of images
    yy, xx = torch.meshgrid(torch.arange(32, device=dev), torch.arange(32, device=dev), indexing="ij")
    cy, cx = torch.randint(0, 32, (2, n, 1, 1), device=dev); h, w = torch.randint(3, 12, (2, n, 1, 1), device=dev)
    box = ((yy - cy).abs() < h) & ((xx - cx).abs() < w) & (torch.rand(n, 1, 1, device=dev) < 0.35)
    al = al * (~box[:, None]).float()
    # background shading: a random linear gradient; foreground and background levels vary (contrast changes)
    gy, gx = (torch.rand(2, n, 1, 1, 1, device=dev) - 0.5) * 0.3
    bg = 0.75 + 0.18 * torch.rand(n, 1, 1, 1, device=dev) + gy * (yy / 31 - 0.5) + gx * (xx / 31 - 0.5)
    fg = 0.12 + 0.4 * torch.rand(n, 1, 1, 1, device=dev)
    img = bg * (1 - al) + fg * al
    blur = torch.rand(n, device=dev) < 0.5
    img = torch.where(blur[:, None, None, None], F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, 1), img)
    # ranges fitted to the real images (fable_notes.md round 2): no black specks, fewer white ones
    img = img + (0.04 + 0.10 * torch.rand(n, 1, 1, 1, device=dev)) * torch.randn_like(img)
    sp = torch.rand_like(img); img = torch.where(sp > 0.9975, 1.0, img)
    return img.clamp(0, 1), j

def render(src, labels, n, max_rot=np.pi / 3, j=None):
    if j is None: j = torch.randint(0, len(src), (n,), device=dev)
    x = src[j]
    ang = (torch.rand(n, device=dev) * 2 - 1) * max_rot
    sc = 1 / (0.65 + 0.5 * torch.rand(n, device=dev))
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    th = torch.stack([torch.stack([cos * flip, -sin, (torch.rand(n, device=dev) - .5) * .4], 1),
                      torch.stack([sin * flip, cos, (torch.rand(n, device=dev) - .5) * .4], 1)], 1)
    g = F.affine_grid(th, (n, 2, 32, 32), align_corners=False)
    x = F.grid_sample(x, g, align_corners=False)
    alpha, gray = x[:, :1], x[:, 1:]
    bg = 0.75 + 0.18 * torch.rand(n, 1, 1, 1, device=dev)
    fg = 0.15 + 0.35 * torch.rand(n, 1, 1, 1, device=dev)
    tex = torch.rand(n, 1, 1, 1, device=dev) * 0.5
    img = bg * (1 - alpha) + (fg + tex * (gray - 0.5)) * alpha
    img = img + (0.06 + 0.12 * torch.rand(n, 1, 1, 1, device=dev)) * torch.randn_like(img)
    sp = torch.rand_like(img); img = torch.where(sp > 0.9975, 1.0, img)
    return img.clamp(0, 1), labels[j]
