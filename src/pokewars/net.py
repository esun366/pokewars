"""Identity classifiers for 32x32 grayscale silhouettes, their input scaling, training augmentation
and test-time views.

Why two architectures: the final ensemble pairs a ResNet (width 2.0, 3 blocks per stage: 97.4%
held-out top-1 with the level renderer) with a ConvNeXt (98.1%; it needs AdamW, since with SGD
its 1e-6 layer scales never move); they make different errors. Both keep a stride-1 3x3 stem,
since the inputs are only 32x32 (timm's models downsample 4x in the stem).

Why near16 views: the mean of class probabilities over 16 near-identity views (flips x small
turns, zoom-out, light blur, lower contrast) gives +0.3 to +0.6 top-1 per model and +1.2 local
score on a 7-model ensemble; wider rotations hurt (experiments/notes/fableB_notes.md).

Module attribute names (b, sc, f, g) are part of the saved checkpoints' keys.
"""

import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d
from kornia.geometry.transform import get_rotation_matrix2d, warp_affine
from torch import nn

from pokewars.data import GRAY


def _conv_block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
        nn.BatchNorm2d(cout),
    )


class Res(nn.Module):
    """residual block: two 3x3 convs, 1x1 projection shortcut when the shape changes"""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.b = _conv_block(cin, cout, stride)
        same = cin == cout and stride == 1
        self.sc = (
            nn.Identity()
            if same
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        return F.gelu(self.b(x) + self.sc(x))


class CnxBlock(nn.Module):
    """convnext block with batchnorm: depthwise 7x7, 4x pointwise expansion, scaled residual"""

    def __init__(self, dim: int):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(dim, dim, 7, 1, 3, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, 4 * dim, 1),
            nn.GELU(),
            nn.Conv2d(4 * dim, dim, 1),
        )
        self.g = nn.Parameter(torch.full((1, dim, 1, 1), 1e-6))

    def forward(self, x):
        return x + self.g * self.f(x)


def _stage_widths(width: float) -> list[int]:
    return [int(w * width) for w in (64, 128, 256, 512)]


def make_cnx(n_out: int, width: float = 1.0, drop: float = 0.2) -> nn.Sequential:
    """convnext: stride-1 stem keeps the full 32x32 detail; stages at 32, 16, 8, 4 px with
    (2, 2, 6, 2) blocks"""
    dims = _stage_widths(width)
    layers = [nn.Conv2d(1, dims[0], 3, 1, 1, bias=False), nn.BatchNorm2d(dims[0])]
    for k, (dim, blocks) in enumerate(zip(dims, (2, 2, 6, 2), strict=True)):
        if k:
            layers += [nn.BatchNorm2d(dims[k - 1]), nn.Conv2d(dims[k - 1], dim, 2, 2)]
        layers += [CnxBlock(dim) for _ in range(blocks)]
    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.BatchNorm1d(dims[-1]), nn.Dropout(drop)]
    return nn.Sequential(*layers, *head, nn.Linear(dims[-1], n_out))


def make_resnet(n_out: int, width: float = 1.0, drop: float = 0.2, depth: int = 2) -> nn.Sequential:
    """resnet with `depth` residual blocks per stage (2 is resnet-18-like); stages at 32, 16, 8, 4 px"""
    dims = _stage_widths(width)
    layers, cin = [], dims[0]
    for cout, stride in zip(dims, (1, 2, 2, 2), strict=True):
        layers += [Res(cin, cout, stride)] + [Res(cout, cout, 1) for _ in range(depth - 1)]
        cin = cout
    stem = [nn.Conv2d(1, dims[0], 3, 1, 1, bias=False), nn.BatchNorm2d(dims[0]), nn.GELU()]
    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(dims[-1], n_out)]
    return nn.Sequential(*stem, *layers, *head)


def make_net(n_out: int, arch: str = "resnet", width: float = 1.0, drop: float = 0.2, depth: int = 2):
    if arch == "cnx":
        return make_cnx(n_out, width, drop)
    if arch == "resnet":
        return make_resnet(n_out, width, drop, depth)
    raise ValueError(f"unknown arch {arch!r}")


MEAN, STD = 0.65, 0.22  # of the dataset images, intensity in [0, 1]
PAD = 1.5  # normalised value warps pad with, near the light background


def normalize(x: torch.Tensor) -> torch.Tensor:
    """gray levels (uint8 images, or floats in 0..GRAY) -> network input"""
    return (x.float() / GRAY - MEAN) / STD


MAX_SHIFT = 0.15  # affine-grid units (the image spans 2): 2.4 px on a 32 px image


def random_affine(n: int, rot: float, scale: float, flip_p: float, device) -> torch.Tensor:
    """(n, 2, 3) affine-grid matrices: mirror with chance flip_p, rotation uniform in +-rot degrees,
    zoom log-uniform in exp(+-scale), shift uniform in +-MAX_SHIFT"""
    angle = (torch.rand(n, device=device) * 2 - 1) * np.pi * rot / 180
    zoom = torch.exp((torch.rand(n, device=device) * 2 - 1) * scale)
    flip = torch.where(torch.rand(n, device=device) < flip_p, -1.0, 1.0)
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    shift_x, shift_y = ((torch.rand(n, device=device) - 0.5) * 2 * MAX_SHIFT for _ in range(2))
    row_x = torch.stack([cos * flip, -sin, shift_x], 1)
    row_y = torch.stack([sin * flip, cos, shift_y], 1)
    return torch.stack([row_x, row_y], 1)


def augment(x: torch.Tensor, rot: float, scale: float, flip_p: float = 0.5) -> torch.Tensor:
    """training augmentation of normalised images (n, 1, 32, 32) by random_affine; uncovered
    pixels get PAD"""
    grid = F.affine_grid(random_affine(len(x), rot, scale, flip_p, x.device), x.shape, align_corners=False)
    return F.grid_sample(x - PAD, grid, padding_mode="zeros", align_corners=False) + PAD


def _turn(x, degrees, zoom):
    """the same rotation and zoom for every image"""
    n, dev = len(x), x.device
    center = torch.full((n, 2), (x.shape[-1] - 1) / 2, device=dev)
    M = get_rotation_matrix2d(
        center, torch.full((n,), float(degrees), device=dev), torch.full((n, 2), zoom, device=dev)
    )
    return warp_affine(x - PAD, M.to(x.dtype), x.shape[-2:]) + PAD


def _contrast(x, gain):
    """stretch around each image's median"""
    median = x.flatten(1).median(1).values.view(-1, 1, 1, 1)
    return (x - median) * gain + median


def tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    """the near16 view set: both mirror states x {identity, +-10 deg, zoom 0.9, blur sigma 0.6,
    contrast x0.8, +-15 deg with zoom 0.9}"""
    views = []
    for v in (x, x.flip(3)):
        blur = gaussian_blur2d(v, (5, 5), (0.6, 0.6), border_type="replicate")
        views += [v, _turn(v, 10, 1.0), _turn(v, -10, 1.0), _turn(v, 0, 0.9), blur]
        views += [_contrast(v, 0.8), _turn(v, 15, 0.9), _turn(v, -15, 0.9)]
    return views


@torch.no_grad()
def predict_probs(model: nn.Module, imgs: torch.Tensor, index: np.ndarray, batch: int = 4096) -> torch.Tensor:
    """mean class probabilities over the near16 views for imgs[index] (uint8, on the model's device)"""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    with torch.autocast(dev.type, torch.bfloat16):
        for start in range(0, len(index), batch):
            x = normalize(imgs[index[start : start + batch]].to(dev)[:, None]).to(
                memory_format=torch.channels_last
            )
            views = tta_views(x)
            out.append((sum(F.softmax(model(v).float(), 1) for v in views) / len(views)).cpu())
    return torch.cat(out)
