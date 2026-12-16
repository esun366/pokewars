import copy
import dataclasses
import json
import logging
import tomllib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR

from pokewars.data import (
    GRAY,
    MAPPING,
    MASK_WEIGHTS,
    MASKS,
    N_IDS,
    N_SPECIES,
    SPLIT,
    TRUST,
    device,
    labeled_images,
    load_cache,
    run_dir,
)
from pokewars.net import augment, make_net, normalize, predict_probs
from pokewars.render import load_masks, render_levels

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Recipe:
    epochs: int
    arch: str
    width: float
    drop: float
    optimizer: str
    lr: float
    weight_decay: float
    batch_size: int  # real images only; the same number of renders is added
    ema: float
    rot: float
    scale: float
    depth: int = 2


def load_recipe(path: Path) -> Recipe:
    with open(path, "rb") as f:
        return Recipe(**tomllib.load(f))


@dataclasses.dataclass
class Images:
    imgs: torch.Tensor
    train_img: torch.Tensor
    train_id: torch.Tensor
    hold_img: np.ndarray
    hold_id: np.ndarray


@dataclasses.dataclass
class Sources:
    masks: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


def load_images(cache: dict, full: bool, pseudo: Path | None, dev: str) -> Images:
    lab_img, lab_id = labeled_images(cache)
    held = np.zeros(len(lab_img), bool) if full else np.isin(lab_img, np.load(SPLIT)["hold_img"])
    train_img, train_id = lab_img[~held], lab_id[~held]
    if pseudo:
        labels = np.load(pseudo)
        train_img, train_id = (
            np.concatenate([train_img, labels["img"]]),
            np.concatenate([train_id, labels["id"]]),
        )
    log.info(f"train images {len(train_img)}, held out {held.sum()}")
    imgs = torch.tensor(cache["imgs"]).to(dev)
    train_img, train_id = torch.tensor(train_img, device=dev), torch.tensor(train_id, device=dev)
    return Images(imgs, train_img, train_id, lab_img[held], lab_id[held])


def load_sources(dev: str) -> Sources:
    masks, dex0 = load_masks(MASKS, dev)
    mapping = np.load(MAPPING)
    dex_to_anon = np.zeros(N_SPECIES, int)
    dex_to_anon[mapping["dex"] - 1] = mapping["anon"]
    trusted = torch.tensor(np.isin(dex0.cpu().numpy() + 1, np.load(TRUST)["dex"]), device=dev)
    weights = torch.tensor(np.load(MASK_WEIGHTS), device=dev).float()[trusted]
    log.info(f"synthetic sources {trusted.sum().item()}")
    return Sources(masks[trusted], torch.tensor(dex_to_anon, device=dev)[dex0[trusted]], weights)


class WeightAverage:
    def __init__(self, net: torch.nn.Module, decay: float):
        self.module, self.decay = copy.deepcopy(net).eval(), decay

    @torch.no_grad()
    def update(self, net: torch.nn.Module) -> None:
        for mine, theirs in zip(self.module.parameters(), net.parameters(), strict=True):
            mine.lerp_(theirs, 1 - self.decay)
        # batch-norm statistics must match the averaged weights
        for mine, theirs in zip(self.module.buffers(), net.buffers(), strict=True):
            if mine.is_floating_point():
                mine.lerp_(theirs, 1 - self.decay)
            else:
                mine.copy_(theirs)


def make_optimizer(net: torch.nn.Module, recipe: Recipe) -> torch.optim.Optimizer:
    if recipe.optimizer == "sgd":
        # OneCycleLR overrides this momentum
        return torch.optim.SGD(
            net.parameters(), lr=recipe.lr, momentum=0.9, nesterov=True, weight_decay=recipe.weight_decay
        )
    if recipe.optimizer == "adamw":
        # layer scales are (1, d, 1, 1) and must not decay
        decay = [p for p in net.parameters() if p.ndim > 1 and p.shape[0] != 1]
        rest = [p for p in net.parameters() if not (p.ndim > 1 and p.shape[0] != 1)]
        groups = [dict(params=decay, weight_decay=recipe.weight_decay), dict(params=rest, weight_decay=0.0)]
        return torch.optim.AdamW(groups, lr=recipe.lr)
    raise ValueError(f"unknown optimizer {recipe.optimizer!r}")


def batch_loss(net, x: torch.Tensor, ids: torch.Tensor, sources: Sources) -> torch.Tensor:
    with torch.autocast(x.device.type, torch.bfloat16):
        renders, rows = render_levels(sources.masks, len(x), sources.weights)
        x = torch.cat([x, normalize(renders * GRAY)]).to(memory_format=torch.channels_last)
        return F.cross_entropy(net(x), torch.cat([ids, sources.ids[rows]]))


def held_out_top1(model: torch.nn.Module, data: Images) -> float:
    P = predict_probs(model, data.imgs, data.hold_img)
    return float((P.argmax(1).numpy() == data.hold_id).mean())


def train(recipe: Recipe, data: Images, sources: Sources) -> torch.nn.Module:
    dev, bs = data.imgs.device, recipe.batch_size
    net = make_net(N_IDS, recipe.arch, recipe.width, recipe.drop, recipe.depth).to(dev)
    net = net.to(memory_format=torch.channels_last)
    ema = WeightAverage(net, recipe.ema)
    opt = make_optimizer(net, recipe)
    steps_per_epoch = len(data.train_img) // bs
    sched = OneCycleLR(opt, recipe.lr, total_steps=recipe.epochs * steps_per_epoch, pct_start=0.15)
    for epoch in range(recipe.epochs):
        net.train()
        order, total = torch.randperm(len(data.train_img), device=dev), torch.zeros((), device=dev)
        for batch in order[: steps_per_epoch * bs].view(steps_per_epoch, bs):
            x = augment(normalize(data.imgs[data.train_img[batch]][:, None]), recipe.rot, recipe.scale)
            loss = batch_loss(net, x, data.train_id[batch], sources)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(net)
            total += loss.detach()
        check = len(data.hold_img) > 0 and (epoch % 5 == 4 or epoch == recipe.epochs - 1)
        top1 = f" held-out top-1 {held_out_top1(ema.module, data):.4f}" if check else ""
        log.info(f"epoch {epoch + 1}/{recipe.epochs} loss {total.item() / steps_per_epoch:.3f}{top1}")
    return ema.module


def train_command(
    recipe: Path, seed: int, full: bool = False, pseudo: Path | None = None, cache: Path = Path("cache.npz")
) -> Path:
    """Train one classifier into runs/<recipe>/<seed>-<split|full>/."""
    out = run_dir(recipe, seed, full)
    if out.exists():
        raise FileExistsError(f"{out} exists: delete it or use another seed")
    torch.backends.cudnn.benchmark = True
    config = load_recipe(recipe)
    torch.manual_seed(seed)
    dev = device()
    data = load_images(load_cache(cache), full, pseudo, dev)
    model = train(config, data, load_sources(dev))
    out.mkdir(parents=True)
    torch.save(model.state_dict(), out / "model.pt")
    P = predict_probs(model, data.imgs, np.arange(len(data.imgs))).half().numpy()
    np.savez(out / "probs.npz", P=P)
    settings = dataclasses.asdict(config) | dict(seed=seed, full=full, pseudo=str(pseudo or ""))
    (out / "config.toml").write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items()))
    log.info(f"saved {out}")
    return out
