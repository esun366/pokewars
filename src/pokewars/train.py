"""Train one identity classifier (image -> anonymous id) from a recipe config.

Why: a row's score is fixed by its pair of identities, so the pipeline needs P(id | image) for
every image. A run trains on the real labeled images (minus the local test images unless
`--full`), pseudo-labeled test and unlabeled images (`pokewars labels`; each round of labels
added about +1 to +2 points of top-1) and, in every batch, as many synthetic renders of the
source silhouettes (render.py). It writes the averaged weights (model.pt), near16 probs for every
cached image (probs.npz) and the resolved settings (config.toml) to runs/<recipe>/<seed>-<split|full>/.

Recipes live in configs/*.toml; MODELS.md lists the runs behind the submitted ensemble.
"""

import copy
import dataclasses
import hashlib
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
    """one training recipe; configs/*.toml set every field without a default"""

    epochs: int
    arch: str  # "resnet" or "cnx"
    width: float  # channel multiplier
    drop: float  # dropout before the last layer
    optimizer: str  # "sgd" (nesterov) or "adamw" (decays conv and linear weights only)
    lr: float  # peak of the one-cycle schedule
    weight_decay: float
    batch_size: int  # real images per batch; as many renders are added
    label_smoothing: float
    ema: float  # decay of the weight average used for prediction and saving
    rot: float  # real-image augmentation: max rotation in degrees
    scale: float  # real-image augmentation: log-range of zoom
    depth: int = 2  # resnet blocks per stage (unused by cnx)
    flip: float = 0.5  # real-image augmentation: mirror probability
    masks: Path = MASKS  # source silhouettes (masks.py)
    mask_weights: Path = MASK_WEIGHTS  # per-mask render weights (masks.py)
    mapping: Path = MAPPING  # anonymous id <-> Pokedex number (mapping.py)
    trust: Path = TRUST  # Pokedex numbers whose mapping is trusted; only these are rendered


def load_recipe(path: Path) -> Recipe:
    with open(path, "rb") as f:
        return Recipe(**tomllib.load(f))


@dataclasses.dataclass
class Images:
    """the cached images on the training device, the training set and the held-out labeled images"""

    imgs: torch.Tensor
    train_img: torch.Tensor
    train_id: torch.Tensor
    hold_img: np.ndarray
    hold_id: np.ndarray


@dataclasses.dataclass
class Sources:
    """silhouettes to render, the anonymous id of each and the per-mask render weights"""

    masks: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


def load_images(cache: dict, full: bool, pseudo: Path | None, dev: str) -> Images:
    """labeled images minus the local test images (unless `full`), plus pseudo-labeled images"""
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
    imgs = torch.tensor(cache["imgs"]).to(dev)  # ~400 MB; on the gpu so batching is not cpu-bound
    train_img, train_id = torch.tensor(train_img, device=dev), torch.tensor(train_id, device=dev)
    return Images(imgs, train_img, train_id, lab_img[held], lab_id[held])


def load_sources(recipe: Recipe, dev: str) -> Sources:
    """only trusted species are rendered, so a wrong mapping cannot fight the real labels"""
    masks, dex0 = load_masks(recipe.masks, dev)
    mapping = np.load(recipe.mapping)
    dex_to_anon = np.zeros(N_SPECIES, int)  # indexed by dex - 1
    dex_to_anon[mapping["dex"] - 1] = mapping["anon"]
    trusted = torch.tensor(np.isin(dex0.cpu().numpy() + 1, np.load(recipe.trust)["dex"]), device=dev)
    weights = torch.tensor(np.load(recipe.mask_weights), device=dev).float()[trusted]
    log.info(f"synthetic sources {trusted.sum().item()}")
    return Sources(masks[trusted], torch.tensor(dex_to_anon, device=dev)[dex0[trusted]], weights)


class WeightAverage:
    """exponential moving average of the weights, starting from the untrained net; batch-norm
    statistics are averaged too so they match the averaged weights (copying them caused mid-run
    dips), integer buffers are copied"""

    def __init__(self, net: torch.nn.Module, decay: float):
        self.module, self.decay = copy.deepcopy(net).eval(), decay

    @torch.no_grad()
    def update(self, net: torch.nn.Module) -> None:
        for mine, theirs in zip(self.module.parameters(), net.parameters(), strict=True):
            mine.lerp_(theirs, 1 - self.decay)
        for mine, theirs in zip(self.module.buffers(), net.buffers(), strict=True):
            mine.lerp_(theirs, 1 - self.decay) if mine.is_floating_point() else mine.copy_(theirs)


def make_optimizer(net: torch.nn.Module, recipe: Recipe) -> torch.optim.Optimizer:
    if recipe.optimizer == "sgd":
        return torch.optim.SGD(
            net.parameters(), lr=recipe.lr, momentum=0.9, nesterov=True, weight_decay=recipe.weight_decay
        )
    if recipe.optimizer == "adamw":
        # conv and linear weights decay; norms, biases and the (1, d, 1, 1) layer scales do not
        decay = [p for p in net.parameters() if p.ndim > 1 and p.shape[0] != 1]
        rest = [p for p in net.parameters() if not (p.ndim > 1 and p.shape[0] != 1)]
        groups = [dict(params=decay, weight_decay=recipe.weight_decay), dict(params=rest, weight_decay=0.0)]
        return torch.optim.AdamW(groups, lr=recipe.lr)
    raise ValueError(f"unknown optimizer {recipe.optimizer!r}")


def batch_loss(net, x: torch.Tensor, ids: torch.Tensor, sources: Sources, recipe: Recipe) -> torch.Tensor:
    """cross-entropy on augmented real images plus as many fresh renders"""
    with torch.autocast(x.device.type, torch.bfloat16):  # the renders are drawn under autocast too
        renders, rows = render_levels(sources.masks, len(x), sources.weights)
        x = torch.cat([x, normalize(renders * GRAY)]).to(memory_format=torch.channels_last)
        ids = torch.cat([ids, sources.ids[rows]])
        return F.cross_entropy(net(x), ids, label_smoothing=recipe.label_smoothing)


def held_out_top1(model: torch.nn.Module, data: Images) -> float:
    P = predict_probs(model, data.imgs, data.hold_img)
    return float((P.argmax(1).numpy() == data.hold_id).mean())


def train(recipe: Recipe, data: Images, sources: Sources) -> torch.nn.Module:
    """train one classifier; returns the weight-averaged model"""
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
            x = augment(
                normalize(data.imgs[data.train_img[batch]][:, None]), recipe.rot, recipe.scale, recipe.flip
            )
            loss = batch_loss(net, x, data.train_id[batch], sources, recipe)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(net)
            total += loss.detach()
        check = len(data.hold_img) and (epoch % 5 == 4 or epoch == recipe.epochs - 1)
        top1 = f" held-out top-1 {held_out_top1(ema.module, data):.4f}" if check else ""
        log.info(f"epoch {epoch + 1}/{recipe.epochs} loss {total.item() / steps_per_epoch:.3f}{top1}")
    return ema.module


DONE = "done"  # written last into a run directory, so an interrupted run never counts as finished


def _sha256(path: Path | None) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else ""


def provenance(recipe: Recipe, seed: int, full: bool, pseudo: Path | None, cache: Path) -> dict:
    """the resolved recipe, the run's identity and a sha256 of every input file"""
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(recipe).items()}
    inputs = dict(
        cache=cache, split=SPLIT, pseudo=pseudo, masks=recipe.masks, mask_weights=recipe.mask_weights
    )
    inputs |= dict(mapping=recipe.mapping, trust=recipe.trust)
    hashes = {f"sha256_{name}": _sha256(path) for name, path in inputs.items()}
    return settings | dict(seed=seed, full=full, pseudo=str(pseudo or "")) | hashes


def finished_run(out: Path, expected: dict) -> bool:
    """True if `out` holds a finished run with exactly these settings and inputs; raises if it holds
    a different or unfinished run, rather than silently reusing or overwriting it"""
    if not out.exists():
        return False
    if not (out / DONE).exists():
        raise RuntimeError(f"{out} has no completion marker (interrupted or older run): delete it to retrain")
    with open(out / "config.toml", "rb") as f:
        saved = tomllib.load(f)
    changed = sorted(k for k in expected.keys() | saved.keys() if saved.get(k) != expected.get(k))
    if changed:
        raise RuntimeError(
            f"{out} was trained with different {', '.join(changed)}: delete it or use another seed"
        )
    return True


def save_run(out: Path, model: torch.nn.Module, data: Images, settings: dict) -> None:
    """model.pt, near16 probs of every cached image, the provenance and the completion marker"""
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    P = predict_probs(model, data.imgs, np.arange(len(data.imgs))).half().numpy()
    np.savez(out / "probs.npz", P=P, hold_img=data.hold_img, hold_id=data.hold_id)
    (out / "config.toml").write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items()))
    (out / DONE).touch()
    log.info(f"saved {out}")


def train_command(
    recipe: Path,
    seed: int,
    full: bool = False,
    pseudo: Path | None = None,
    epochs: int | None = None,
    cache: Path = Path("cache.npz"),
) -> Path:
    """Train a classifier from a recipe; writes runs/<recipe>/<seed>-<split|full>/.

    full: train on every labeled image (default: hold out the local test images).
    pseudo: npz of pseudo labels (img, id) from `pokewars labels`.
    A finished run with the same settings and inputs is reused; a different one is an error.
    """
    torch.backends.cudnn.benchmark = True
    config = load_recipe(recipe)
    if epochs:
        config = dataclasses.replace(config, epochs=epochs)
    out, settings = run_dir(recipe, seed, full), provenance(config, seed, full, pseudo, cache)
    if finished_run(out, settings):
        log.info(f"reusing {out}")
        return out
    torch.manual_seed(seed)
    dev = device()
    data = load_images(load_cache(cache), full, pseudo, dev)
    save_run(out, train(config, data, load_sources(config, dev)), data, settings)
    return out
