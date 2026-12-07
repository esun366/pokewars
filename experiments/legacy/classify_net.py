# small resnet for 32x32 grayscale inputs
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
dev = "cuda"

def block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))

class Res(nn.Module):
    def __init__(s, cin, cout, stride):
        super().__init__(); s.b = block(cin, cout, stride)
        s.sc = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(s, x): return F.gelu(s.b(x) + s.sc(x))

class CnxBlock(nn.Module):
    # convnext block with batchnorm (trains with our sgd recipe): depthwise 7x7, 4x pointwise expansion, residual
    def __init__(s, d):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(d, d, 7, 1, 3, groups=d, bias=False), nn.BatchNorm2d(d),
                            nn.Conv2d(d, 4 * d, 1), nn.GELU(), nn.Conv2d(4 * d, d, 1))
        s.g = nn.Parameter(torch.full((1, d, 1, 1), 1e-6))
    def forward(s, x): return x + s.g * s.f(x)

def make_cnx(n_out, width=1.0, drop=0.2):
    # stride-1 stem keeps the full 32x32 detail; stages at 32, 16, 8, 4 with (2, 2, 6, 2) blocks
    dims = [int(w * width) for w in (64, 128, 256, 512)]
    layers = [nn.Conv2d(1, dims[0], 3, 1, 1, bias=False), nn.BatchNorm2d(dims[0])]
    for k, (d, n) in enumerate(zip(dims, (2, 2, 6, 2))):
        if k: layers += [nn.BatchNorm2d(dims[k - 1]), nn.Conv2d(dims[k - 1], d, 2, 2)]
        layers += [CnxBlock(d) for _ in range(n)]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.BatchNorm1d(dims[-1]), nn.Dropout(drop), nn.Linear(dims[-1], n_out))

def make_net(n_out, width=1.0, drop=0.2, depth=None):
    if os.environ.get("ARCH") == "cnx": return make_cnx(n_out, width, drop)
    # depth: residual blocks per stage (2 is resnet-18-like); DEPTH env sets it so every loader rebuilds the same net
    depth = depth or int(os.environ.get("DEPTH", 2))
    a, b, c, d = (int(w * width) for w in (64, 128, 256, 512))
    layers, cin = [], a
    for cout, stride in ((a, 1), (b, 2), (c, 2), (d, 2)):
        layers += [Res(cin, cout, stride)] + [Res(cout, cout, 1) for _ in range(depth - 1)]; cin = cout
    return nn.Sequential(nn.Conv2d(1, a, 3, 1, 1, bias=False), nn.BatchNorm2d(a), nn.GELU(), *layers,
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(d, n_out))


# input scaling and training augmentation for uint8 32x32 dataset images
def norm(x): return (x.float() / 255 - 0.65) / 0.22
def augment(x, rot=180.0, scale=0.25, photo=True, noise=True, flip_p=0.5):
    # rot in degrees; scale is the log-range of zoom; photo jitters contrast and brightness; noise adds gaussian noise
    n = len(x)
    ang = (torch.rand(n, device=dev) * 2 - 1) * np.pi * rot / 180
    sc = torch.exp((torch.rand(n, device=dev) * 2 - 1) * scale)
    flip = torch.where(torch.rand(n, device=dev) < flip_p, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.stack([torch.stack([cos * flip, -sin, (torch.rand(n, device=dev) - .5) * .3], 1),
                      torch.stack([sin * flip, cos, (torch.rand(n, device=dev) - .5) * .3], 1)], 1)
    g = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x - 1.5, g, padding_mode="zeros", align_corners=False) + 1.5  # pad with background-ish value
    if photo: x = x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=dev)) + 0.3 * torch.randn(n, 1, 1, 1, device=dev)
    if noise: x = x + 0.3 * torch.rand(n, 1, 1, 1, device=dev) * torch.randn_like(x)
    return x


def _affine(x, deg, scale):
    a = np.deg2rad(deg); s = 1 / scale
    th = torch.tensor([[np.cos(a) * s, -np.sin(a) * s, 0], [np.sin(a) * s, np.cos(a) * s, 0]], device=x.device, dtype=x.dtype)
    g = F.affine_grid(th[None].expand(len(x), 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x - 1.5, g, align_corners=False) + 1.5

def _blur(x, sig):
    k = torch.arange(-2, 3, device=x.device, dtype=x.dtype); k = torch.exp(-k ** 2 / (2 * sig ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 5))
    return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1))

def _contrast(x, g):  # stretch around the per-image median
    m = x.flatten(1).median(1).values.view(-1, 1, 1, 1); return (x - m) * g + m

def tta_views(x, kind="full"):
    # kind "small": flips, turns of 0, +-15 and +-30 degrees, and 2 zooms; for models trained with ROT=45
    # measured on the local split for a ROT=45 model: small 94.6%, full 94.3%
    flips = (x, x.flip(3))
    if kind == "near16":
        # near-identity views beat wider turns (fableB_notes.md): +0.35 to +0.6 top-1 per model over "small"
        return [w for v in flips for w in (v, _affine(v, 10, 1.0), _affine(v, -10, 1.0), _affine(v, 0, 0.9), _blur(v, 0.6),
                                            _contrast(v, 0.8), _affine(v, 15, 0.9), _affine(v, -15, 0.9))]
    if kind == "small":
        return [_affine(v, a, 1.0) for v in flips for a in (0, -15, 15, -30, 30)] + [_affine(v, 0, s) for v in flips for s in (0.9, 1.1)]
    # full: 24 views: 8 right-angle rotations and flips, the same turned 45 degrees, and 4 zooms
    # measured on the local split: 8 views 91.7%, 16 views 92.4%, 24 views 92.8%
    flips = (x, x.flip(3))
    return ([torch.rot90(v, r, dims=(2, 3)) for v in flips for r in range(4)]
            + [torch.rot90(_affine(v, 45, 1.0), r, dims=(2, 3)) for v in flips for r in range(4)]
            + [_affine(v, 0, s) for v in flips for s in (0.9, 1.1)])
