"""Synthetic training images: noisy 32x32 renders of the source silhouettes (masks.py).

Why: the classifiers see only about 67 real images per species, and the renders add unlimited
pose and noise variety for every species. The renderer copies the organizers' degradation
recipe ("mirroring, rotation, scaling, cropping, bounded occlusion, background shading, blur,
contrast changes, noise, 32x32 grayscale"), with every range measured on real images by
inverse rendering (experiments/notes/fable10_notes.md).

The real generator has three difficulty levels that make rotation (to +-90 deg), blur, contrast,
shift, size, noise, specks and occlusion harder together, and `render_levels` copies that. Over
the earlier renderer with independent ranges (experiments/legacy/fable9_render.py) it took a
single model from 96.6% to 97.4% held-out top-1.

render_levels: pick masks -> sample each image's level settings -> warp -> occlude -> shade ->
blur -> noise -> specks.
"""

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d

from pokewars.data import GRAY

SIZE = 32  # output side, px
RENDER_SIZE = 64  # masks are sampled at this side, then averaged down to SIZE
PIXELS = SIZE * SIZE
DARK, BRIGHT = 25, 245  # the gray levels of the real images' specks
BLUR_TAPS = 9


@dataclasses.dataclass(frozen=True)
class Level:
    """one difficulty level; pairs are uniform (low, high) ranges"""

    share: float  # of all images
    rot: float  # max rotation, degrees
    size: tuple[float, float]  # object size relative to the frame
    shift: float  # max centre shift, affine-grid units
    blur: tuple[float, float]  # gaussian sigma, px
    noise: tuple[float, float]  # noise sd, gray levels
    contrast: tuple[float, float]  # background minus silhouette, gray levels
    specks: tuple[float, float]  # specks per image
    bright_off: float  # pixels per image that land on BRIGHT by noise alone
    occlusion: float  # share of images with a cut-out rectangle
    occlusion_half: tuple[float, float]  # rectangle half side, px


LEVELS = (
    Level(
        0.11, 30, (0.70, 1.02), 0.33, (0.25, 0.47), (9.5, 16.0), (118, 162), (2, 11), 2.0, 0.40, (1.5, 2.6)
    ),
    Level(
        0.34, 57, (0.74, 1.15), 0.50, (0.30, 0.75), (16.0, 25.0), (92, 150), (7, 22), 2.0, 0.55, (1.5, 4.0)
    ),
    Level(
        0.55, 90, (0.76, 1.24), 0.60, (0.40, 1.10), (25.0, 37.0), (72, 125), (15, 32), 3.0, 0.55, (1.5, 4.5)
    ),
)
SHIFT_POW = 1.6  # shift = range * sign(u) |u|^pow: real shifts sit nearer the centre than uniform
ASPECT = 0.15  # log-uniform stretch along the mask's own axes: real fits give log(sx/sy) sd 0.093
BACKGROUND = (186, 221)  # gray levels
GRADIENT = 19.0  # max linear shading across the frame, gray levels
DARK_SHARE = 0.4  # share of specks that are dark; the rest are bright


@dataclasses.dataclass
class RenderSettings:
    """every image's sampled settings: pose (n,) and (n, 2), image-wide values (n, 1, 1, 1)"""

    angle: torch.Tensor
    scale_x: torch.Tensor
    scale_y: torch.Tensor
    shift: torch.Tensor
    flip: torch.Tensor
    occlusion: torch.Tensor
    occlusion_half: torch.Tensor  # (n, 2) range
    background: torch.Tensor
    gradient: torch.Tensor  # (n, 2, 1, 1): x and y slope
    contrast: torch.Tensor
    blur: torch.Tensor  # (n,)
    noise: torch.Tensor
    dark: torch.Tensor  # share of pixels
    bright: torch.Tensor


def load_masks(path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """masks (m, 1, RENDER_SIZE, RENDER_SIZE) float in [0, 1] and dex0 (m,) from a mask file"""
    z = np.load(path)
    masks = torch.tensor(z["mask"], device=device).float()[:, None] / GRAY
    return masks, torch.tensor(z["dex0"], device=device)


def _of_level(name: str, level: torch.Tensor) -> torch.Tensor:
    """each image's value of a Level field: (n,) for numbers, (n, 2) for ranges"""
    values = [getattr(lv, name) for lv in LEVELS]
    return torch.tensor(values, device=level.device, dtype=torch.float32)[level]


def _uniform(bounds: torch.Tensor) -> torch.Tensor:
    """one uniform draw per row of (n, 2) bounds"""
    low, high = bounds.unbind(1)
    return low + (high - low) * torch.rand(len(bounds), device=bounds.device)


def _symmetric(n: int, device, *shape) -> torch.Tensor:
    return torch.rand(n, *shape, device=device) * 2 - 1


def _per_image(t: torch.Tensor) -> torch.Tensor:
    """(n,) -> (n, 1, 1, 1), to broadcast over images"""
    return t.view(-1, 1, 1, 1)


def sample_settings(level: torch.Tensor) -> RenderSettings:
    """draw every setting of each image from its level's ranges"""
    n, dev = len(level), level.device
    size, stretch = _uniform(_of_level("size", level)), _symmetric(n, dev) * ASPECT / 2
    u = _symmetric(n, dev, 2)
    specks = _uniform(_of_level("specks", level))
    bright = (specks * (1 - DARK_SHARE) - _of_level("bright_off", level)).clamp(min=0)
    return RenderSettings(
        angle=torch.deg2rad(_symmetric(n, dev) * _of_level("rot", level)),
        scale_x=torch.exp(-stretch) / size,
        scale_y=torch.exp(stretch) / size,
        shift=u.sign() * u.abs() ** SHIFT_POW * _of_level("shift", level)[:, None],
        flip=torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0),
        occlusion=_of_level("occlusion", level).view(n, 1, 1),
        occlusion_half=_of_level("occlusion_half", level),
        background=_per_image(BACKGROUND[0] + (BACKGROUND[1] - BACKGROUND[0]) * torch.rand(n, device=dev)),
        gradient=_symmetric(n, dev, 2, 1, 1) * GRADIENT,
        contrast=_per_image(_uniform(_of_level("contrast", level))),
        blur=_uniform(_of_level("blur", level)),
        noise=_per_image(_uniform(_of_level("noise", level))),
        dark=_per_image(specks * DARK_SHARE / PIXELS),
        bright=_per_image(bright / PIXELS),
    )


def _warp(masks: torch.Tensor, s: RenderSettings) -> torch.Tensor:
    """mirror, stretch, rotate and shift each mask at RENDER_SIZE, then average down to SIZE"""
    cos, sin = torch.cos(s.angle), torch.sin(s.angle)
    row_x = torch.stack([cos * s.flip * s.scale_x, -sin * s.scale_x, s.shift[:, 0]], 1)
    row_y = torch.stack([sin * s.flip * s.scale_y, cos * s.scale_y, s.shift[:, 1]], 1)
    grid = F.affine_grid(
        torch.stack([row_x, row_y], 1), (len(masks), 1, RENDER_SIZE, RENDER_SIZE), align_corners=False
    )
    return F.avg_pool2d(F.grid_sample(masks, grid, align_corners=False), RENDER_SIZE // SIZE)


def _occlude(alpha: torch.Tensor, s: RenderSettings, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
    """in an `occlusion` share of images, cut a background rectangle centred on a silhouette pixel"""
    n = len(alpha)
    centre = torch.multinomial(alpha.flatten(1).clamp(min=0) + 1e-6, 1)[:, 0]
    cy, cx = (centre // SIZE).view(n, 1, 1), (centre % SIZE).view(n, 1, 1)
    half_h, half_w = (_uniform(s.occlusion_half).view(n, 1, 1) for _ in range(2))
    hit = torch.rand(n, 1, 1, device=alpha.device) < s.occlusion
    box = ((yy - cy).abs() < half_h) & ((xx - cx).abs() < half_w) & hit
    return alpha * (~box[:, None]).float()


def _shade(alpha: torch.Tensor, s: RenderSettings, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
    """background with a linear gradient, silhouette `contrast` levels darker, in [0, 1]"""
    shading = s.gradient[:, :1] * (xx / (SIZE - 1) - 0.5) + s.gradient[:, 1:] * (yy / (SIZE - 1) - 0.5)
    return (s.background + shading - s.contrast * alpha) / GRAY


def _specks(img: torch.Tensor, s: RenderSettings) -> torch.Tensor:
    """set a `dark` share of pixels to exactly DARK and a `bright` share to exactly BRIGHT"""
    u = torch.rand_like(img)
    return torch.where(u < s.dark, DARK / GRAY, torch.where(u > 1 - s.bright, BRIGHT / GRAY, img))


def render_levels(masks: torch.Tensor, n: int, weights: torch.Tensor | None = None):
    """n renders (n, 1, SIZE, SIZE) in [0, 1] with a difficulty level each, and the mask row of each.

    masks: (m, 1, RENDER_SIZE, RENDER_SIZE) in [0, 1] on any device; weights: per-mask sampling weights
    """
    dev = masks.device
    if weights is None:
        rows = torch.randint(0, len(masks), (n,), device=dev)
    else:
        rows = torch.multinomial(weights, n, replacement=True)
    shares = torch.tensor([lv.share for lv in LEVELS], device=dev)
    s = sample_settings(torch.multinomial(shares, n, replacement=True))
    yy, xx = torch.meshgrid(torch.arange(SIZE, device=dev), torch.arange(SIZE, device=dev), indexing="ij")
    alpha = _occlude(_warp(masks[rows], s), s, yy, xx)
    img = _shade(alpha, s, yy, xx)
    img = gaussian_blur2d(img, (BLUR_TAPS, BLUR_TAPS), s.blur[:, None].repeat(1, 2), border_type="replicate")
    img = (img + s.noise / GRAY * torch.randn_like(img)).clamp(0, 1)
    return _specks(img, s), rows
