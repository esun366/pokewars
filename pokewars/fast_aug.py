import math
import torch
import torch.nn.functional as F

IMG_MEAN = 165.58 / 255.0
IMG_STD = 57.57 / 255.0


def normalize_uint8(x_u8):
    return (x_u8.float() * (1.0 / 255.0) - IMG_MEAN) * (1.0 / IMG_STD)


def gpu_augment_batch(
    x_u8,
    max_rot_deg=180.0,
    scale_range=(0.92, 1.08),
    max_shift=0.06,
    hflip_p=0.5,
    contrast_range=(0.90, 1.10),
    brightness_std=0.04,
    noise_std=0.02,
):
    """
    Fast, fully vectorized MPS-native augmentation for (B, 1, 32, 32) uint8 tensors.
    Returns normalized float32 tensor (B, 1, 32, 32).
    """
    B = x_u8.shape[0]
    dev = x_u8.device
    x = x_u8.float() * (1.0 / 255.0)
    if x.ndim == 3:
        x = x.unsqueeze(1)

    angles = (torch.rand(B, device=dev) * 2.0 - 1.0) * (max_rot_deg * math.pi / 180.0)
    scales = torch.empty(B, device=dev).uniform_(scale_range[0], scale_range[1])
    tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * max_shift
    ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * max_shift
    flips = torch.where(torch.rand(B, device=dev) < hflip_p, -1.0, 1.0)

    c = torch.cos(angles) / scales
    s = torch.sin(angles) / scales

    theta = torch.zeros(B, 2, 3, device=dev, dtype=torch.float32)
    theta[:, 0, 0] = c * flips
    theta[:, 0, 1] = -s
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = s * flips
    theta[:, 1, 1] = c
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    if contrast_range is not None:
        ctr = torch.empty(B, 1, 1, 1, device=dev).uniform_(contrast_range[0], contrast_range[1])
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * ctr + mean
    if brightness_std > 0:
        x = x + torch.randn(B, 1, 1, 1, device=dev) * brightness_std
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std

    x = x.clamp_(0.0, 1.0)
    return (x - IMG_MEAN) * (1.0 / IMG_STD)


def make_tta_views(x_u8, n_views=8):
    """
    Generate deterministic symmetry views (dihedral D4: 4x90deg rotations x optional hflip)
    with zero interpolation blur. Input: (B, 32, 32) or (B, 1, 32, 32) uint8.
    """
    x = normalize_uint8(x_u8)
    if x.ndim == 3:
        x = x.unsqueeze(1)
    views = [
        x,
        torch.rot90(x, 1, dims=(2, 3)),
        torch.rot90(x, 2, dims=(2, 3)),
        torch.rot90(x, 3, dims=(2, 3)),
    ]
    if n_views == 8:
        xf = torch.flip(x, dims=(3,))
        views.extend([
            xf,
            torch.rot90(xf, 1, dims=(2, 3)),
            torch.rot90(xf, 2, dims=(2, 3)),
            torch.rot90(xf, 3, dims=(2, 3)),
        ])
    return views[:n_views]
