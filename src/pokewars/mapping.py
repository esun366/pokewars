import logging
from pathlib import Path

import kornia.augmentation as K
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

from pokewars.data import (
    EXT_DIR,
    GRAY,
    MAPPING,
    MAPPING_TEMPLATES,
    N_IDS,
    N_SPECIES,
    TRUST,
    device,
    labeled_images,
    load_cache,
)
from pokewars.masks import square_image
from pokewars.net import make_net, normalize
from pokewars.render import SIZE

log = logging.getLogger(__name__)


def _alpha_and_gray(path: Path) -> np.ndarray:
    rgba = np.array(square_image(Image.open(path).convert("RGBA"))).astype(np.float32) / GRAY
    gray = rgba[..., :3] @ [0.299, 0.587, 0.114]
    return np.stack([rgba[..., 3], gray]).astype(np.float32)


def load_sprites(dev: str) -> tuple[torch.Tensor, torch.Tensor]:
    sprites, dex0 = [], []
    for folder in ("art", "sprites"):
        for dex in range(1, N_SPECIES + 1):
            for ext in ("png", "gif"):
                path = EXT_DIR / folder / f"{dex}.{ext}"
                if path.exists() and path.stat().st_size > 0:
                    sprites.append(_alpha_and_gray(path))
                    dex0.append(dex - 1)
                    break
    return torch.tensor(np.stack(sprites)).to(dev), torch.tensor(dex0, device=dev)


SPRITE_POSE = K.AugmentationSequential(
    K.RandomHorizontalFlip(),
    K.RandomAffine(degrees=60, translate=(0.1, 0.1), scale=(1 / 1.15, 1 / 0.65), p=1.0),
)
WHITE_SPECK_SHARE = 0.0025


def _per_image_uniform(n: int, low: float, high: float, device) -> torch.Tensor:
    return low + (high - low) * torch.rand(n, 1, 1, 1, device=device)


def render_textured(sprites: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev = sprites.device
    rows = torch.randint(0, len(sprites), (n,), device=dev)
    alpha, gray = F.interpolate(SPRITE_POSE(sprites[rows]), size=SIZE, mode="area").split(1, dim=1)
    background = _per_image_uniform(n, 0.75, 0.93, dev)
    silhouette = _per_image_uniform(n, 0.15, 0.50, dev)
    texture = _per_image_uniform(n, 0.0, 0.5, dev)
    img = background * (1 - alpha) + (silhouette + texture * (gray - 0.5)) * alpha
    img = img + _per_image_uniform(n, 0.06, 0.18, dev) * torch.randn_like(img)
    img = torch.where(torch.rand_like(img) < WHITE_SPECK_SHARE, 1.0, img)
    return img.clamp(0, 1), rows


def train_dex_classifier(steps: int, dev: str) -> torch.nn.Module:
    torch.manual_seed(0)
    sprites, dex0 = load_sprites(dev)
    log.info(f"sprites {tuple(sprites.shape)}")
    net = make_net(N_SPECIES).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps, pct_start=0.1)
    for step in range(steps):
        x, rows = render_textured(sprites, 256)
        x = normalize(x * GRAY).to(memory_format=torch.channels_last)
        with torch.autocast(dev, torch.bfloat16):
            loss = F.cross_entropy(net(x), dex0[rows], label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0:
            log.info(f"step {step}/{steps} loss {loss.item():.3f}")
    return net


@torch.no_grad()
def score_ids(net: torch.nn.Module, cache: dict, dev: str) -> np.ndarray:
    imgs = torch.tensor(cache["imgs"])
    lab_img, lab_id = labeled_images(cache)
    net.eval()
    S = torch.zeros(N_IDS, N_SPECIES)
    with torch.autocast(dev, torch.bfloat16):
        for start in range(0, len(lab_img), 4096):
            x = normalize(imgs[lab_img[start : start + 4096]].to(dev)[:, None])
            logp = (F.log_softmax(net(x).float(), 1) + F.log_softmax(net(x.flip(3)).float(), 1)).cpu() / 2
            S.index_add_(0, torch.tensor(lab_id[start : start + 4096]), logp)
    counts = np.bincount(lab_id, minlength=N_IDS)[:, None]
    return (S.numpy() / np.maximum(counts, 1))[1:]


def map_ids_command(steps: int = 20000, cache: Path = Path("cache.npz"), out: Path = MAPPING) -> None:
    """Assign a Pokedex number to every anonymous id."""
    torch.backends.cudnn.benchmark = True
    dev = device()
    net = train_dex_classifier(steps, dev)
    S = score_ids(net, load_cache(cache), dev)
    top1 = S.argmax(1)
    _, dex0 = linear_sum_assignment(-S)
    log.info(f"unique top dex {len(np.unique(top1))}; assignment = top dex for {(dex0 == top1).mean():.4f}")
    np.savez(out, anon=np.arange(1, N_IDS), dex=dex0 + 1, S=S)


def trust_command(out: Path = TRUST) -> None:
    """Write the Pokedex numbers whose mapping is trusted enough to render."""
    m = np.load(MAPPING)
    trusted = m["S"].argmax(1) + 1 == m["dex"]
    trusted |= np.load(MAPPING_TEMPLATES)["dex"] == m["dex"]
    np.savez(out, dex=np.sort(m["dex"][trusted]))
    log.info(f"trusted {trusted.sum()} of {len(trusted)}")
