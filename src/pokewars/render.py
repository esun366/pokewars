import dataclasses

import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d

from pokewars.data import GRAY

SIZE = 32
RENDER_SIZE = 64
PIXELS = SIZE * SIZE
DARK, BRIGHT = 25, 245
BLUR_TAPS = 9


# blur_sigma and occlusion_half are in px, noise and contrast in gray levels
@dataclasses.dataclass(frozen=True)
class Level:
    share: float
    max_degrees: float
    size: tuple[float, float]
    max_shift: float
    blur_sigma: tuple[float, float]
    noise: tuple[float, float]
    contrast: tuple[float, float]
    specks: tuple[float, float]
    bright_from_noise: float
    occlusion_chance: float
    occlusion_half: tuple[float, float]


# measured on the real images, like the constants below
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
SHIFT_POW = 1.6
ASPECT = 0.15
BACKGROUND = (186, 221)
GRADIENT = 19.0
DARK_SHARE = 0.4


@dataclasses.dataclass
class RenderSettings:
    angle: torch.Tensor
    scale_x: torch.Tensor
    scale_y: torch.Tensor
    shift: torch.Tensor
    flip: torch.Tensor
    occlusion_chance: torch.Tensor
    occlusion_half: torch.Tensor
    background: torch.Tensor
    gradient: torch.Tensor
    contrast: torch.Tensor
    blur_sigma: torch.Tensor
    noise: torch.Tensor
    dark: torch.Tensor
    bright: torch.Tensor


def load_masks(path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    z = np.load(path)
    masks = torch.tensor(z["mask"], device=device).float()[:, None] / GRAY
    return masks, torch.tensor(z["dex0"], device=device)


def _of_level(name: str, level: torch.Tensor) -> torch.Tensor:
    values = [getattr(lv, name) for lv in LEVELS]
    return torch.tensor(values, device=level.device, dtype=torch.float32)[level]


def _uniform(bounds: torch.Tensor) -> torch.Tensor:
    low, high = bounds.unbind(1)
    return low + (high - low) * torch.rand(len(bounds), device=bounds.device)


def _symmetric(n: int, device, *shape) -> torch.Tensor:
    return torch.rand(n, *shape, device=device) * 2 - 1


def _per_image(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1, 1, 1, 1)


def sample_settings(level: torch.Tensor) -> RenderSettings:
    n, dev = len(level), level.device
    size, stretch = _uniform(_of_level("size", level)), _symmetric(n, dev) * ASPECT / 2
    u = _symmetric(n, dev, 2)
    specks = _uniform(_of_level("specks", level))
    bright = (specks * (1 - DARK_SHARE) - _of_level("bright_from_noise", level)).clamp(min=0)
    return RenderSettings(
        angle=torch.deg2rad(_symmetric(n, dev) * _of_level("max_degrees", level)),
        scale_x=torch.exp(-stretch) / size,
        scale_y=torch.exp(stretch) / size,
        shift=u.sign() * u.abs() ** SHIFT_POW * _of_level("max_shift", level)[:, None],
        flip=torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0),
        occlusion_chance=_of_level("occlusion_chance", level).view(n, 1, 1),
        occlusion_half=_of_level("occlusion_half", level),
        background=_per_image(BACKGROUND[0] + (BACKGROUND[1] - BACKGROUND[0]) * torch.rand(n, device=dev)),
        gradient=_symmetric(n, dev, 2, 1, 1) * GRADIENT,
        contrast=_per_image(_uniform(_of_level("contrast", level))),
        blur_sigma=_uniform(_of_level("blur_sigma", level)),
        noise=_per_image(_uniform(_of_level("noise", level))),
        dark=_per_image(specks * DARK_SHARE / PIXELS),
        bright=_per_image(bright / PIXELS),
    )


def _warp(masks: torch.Tensor, s: RenderSettings) -> torch.Tensor:
    cos, sin = torch.cos(s.angle), torch.sin(s.angle)
    row_x = torch.stack([cos * s.flip * s.scale_x, -sin * s.scale_x, s.shift[:, 0]], 1)
    row_y = torch.stack([sin * s.flip * s.scale_y, cos * s.scale_y, s.shift[:, 1]], 1)
    grid = F.affine_grid(
        torch.stack([row_x, row_y], 1), (len(masks), 1, RENDER_SIZE, RENDER_SIZE), align_corners=False
    )
    return F.avg_pool2d(F.grid_sample(masks, grid, align_corners=False), RENDER_SIZE // SIZE)


def _occlude(alpha: torch.Tensor, s: RenderSettings, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
    n = len(alpha)
    centre = torch.multinomial(alpha.flatten(1).clamp(min=0) + 1e-6, 1)[:, 0]
    cy, cx = (centre // SIZE).view(n, 1, 1), (centre % SIZE).view(n, 1, 1)
    half_h, half_w = (_uniform(s.occlusion_half).view(n, 1, 1) for _ in range(2))
    hit = torch.rand(n, 1, 1, device=alpha.device) < s.occlusion_chance
    box = ((yy - cy).abs() < half_h) & ((xx - cx).abs() < half_w) & hit
    return alpha * (~box[:, None]).float()


def _shade(alpha: torch.Tensor, s: RenderSettings, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
    shading = s.gradient[:, :1] * (xx / (SIZE - 1) - 0.5) + s.gradient[:, 1:] * (yy / (SIZE - 1) - 0.5)
    return (s.background + shading - s.contrast * alpha) / GRAY


def _specks(img: torch.Tensor, s: RenderSettings) -> torch.Tensor:
    u = torch.rand_like(img)
    return torch.where(u < s.dark, DARK / GRAY, torch.where(u > 1 - s.bright, BRIGHT / GRAY, img))


def render_levels(masks: torch.Tensor, n: int, weights: torch.Tensor):
    dev = masks.device
    rows = torch.multinomial(weights, n, replacement=True)
    shares = torch.tensor([lv.share for lv in LEVELS], device=dev)
    s = sample_settings(torch.multinomial(shares, n, replacement=True))
    yy, xx = torch.meshgrid(torch.arange(SIZE, device=dev), torch.arange(SIZE, device=dev), indexing="ij")
    alpha = _occlude(_warp(masks[rows], s), s, yy, xx)
    img = _shade(alpha, s, yy, xx)
    img = gaussian_blur2d(
        img, (BLUR_TAPS, BLUR_TAPS), s.blur_sigma[:, None].repeat(1, 2), border_type="replicate"
    )
    img = (img + s.noise / GRAY * torch.randn_like(img)).clamp(0, 1)
    return _specks(img, s), rows
