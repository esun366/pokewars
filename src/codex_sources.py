"""Estimate source on real images by outline after removing pose and size; validate on renders."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import spearmanr
import torch

sys.path.insert(0, str(Path("src").resolve()))
import sprites

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codex_cache import geometry
from codex_signals import features_by_id


def descriptor(raw, alpha=False):
    x = ndimage.gaussian_filter(raw.astype("f"), (0, 0.8, 0.8), mode="nearest")
    if not alpha:
        lo, hi = np.quantile(x, [0.05, 0.85], axis=(1, 2))
        for _ in range(3):
            mask = x < ((lo + hi) / 2)[:, None, None]
            lo = (x * mask).sum((1, 2)) / mask.sum((1, 2)).clip(1)
            hi = (x * ~mask).sum((1, 2)) / (~mask).sum((1, 2)).clip(1)
    else:
        mask = x > 127
    y, u = np.indices(mask.shape[1:])
    w = mask / mask.sum((1, 2), keepdims=True).clip(1)
    cx, cy = (w * u).sum((1, 2)), (w * y).sum((1, 2))
    dx, dy = u - cx[:, None, None], y - cy[:, None, None]
    vx, vy, xy = [(w * z).sum((1, 2)) for z in [dx**2, dy**2, dx * dy]]
    cov = np.stack([vx, xy, xy, vy], axis=-1).reshape(-1, 2, 2)
    eig, vec = np.linalg.eigh(cov)
    v, u = np.meshgrid(np.linspace(-3, 3, 20), np.linspace(-3, 3, 20), indexing="ij")
    grid = (vec * np.sqrt(eig.clip(0.25))[:, None, :]) @ np.stack([u.ravel(), v.ravel()])
    coords = [
        np.broadcast_to(np.arange(len(x))[:, None], grid[:, 0].shape),
        grid[:, 1] + cy[:, None],
        grid[:, 0] + cx[:, None],
    ]
    sampled = ndimage.map_coordinates(mask.astype("f"), coords, order=1, prefilter=False)
    return sampled.reshape(-1, 20, 20)


def compare(raw, d, templates):
    score = []
    for j in range(0, len(d), 256):
        sl = slice(j, j + 256)
        a, t = descriptor(raw[sl]), templates[d[sl]]
        dist = [((t - a[:, None, ::i, ::k]) ** 2).mean((2, 3)) for i in (1, -1) for k in (1, -1)]
        score.append(np.min(dist, axis=0))
    return np.concatenate(score)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(813)
    sprites.dev = "cpu"
    c = np.load("cache.npz")
    raw = c["imgs"]
    hold = np.load("split.npz")["hold_img"]
    lab = c["id1"] > 0
    label = np.zeros(len(raw), int)
    for s in ("1", "2"):
        label[c["tr" + s][lab]] = c["id" + s][lab]
    mp = np.load("mapping.npz")
    dex = np.zeros(1026, int)
    dex[mp["anon"]] = mp["dex"]
    trusted = np.isin(dex, np.load("trust.npz")["dex"])
    hold = hold[trusted[label[hold]]]
    train = np.setdiff1d(np.flatnonzero(label > 0), np.load("split.npz")["hold_img"])
    z = np.load("masks.npz")
    M, d, s = z["mask"], z["dex0"], z["source"]
    t = np.empty((1025, 3, 20, 20), dtype="f")
    for j in range(0, len(d), 256):
        sl = slice(j, j + 256)
        t[d[sl], s[sl]] = descriptor(M[sl], alpha=True)
    masks = torch.from_numpy(M[:, None].astype("f") / 255)
    scs, truth = [], []
    for _ in range(24):
        x, j = sprites.render_silhouettes(masks, 384)
        scs.append(compare((x[:, 0] * 255).numpy(), d[j.numpy()], t))
        truth.extend(s[j.numpy()])
    sim = np.concatenate(scs)
    truth = np.asarray(truth)
    scores = compare(raw[hold], dex[label[hold]] - 1, t)

    def margin(s):
        two = np.sort(s, axis=1)[:, :2]
        return two[:, 1] - two[:, 0]

    cut = np.quantile(margin(sim), 0.8)
    confident = margin(scores) > cut
    print(
        "synthetic source assignment all/top fifth",
        len(truth),
        (sim.argmin(1) == truth).mean(),
        (sim.argmin(1)[margin(sim) > cut] == truth[margin(sim) > cut]).mean(),
        "real trusted/confident",
        len(scores),
        confident.sum(),
        "real confident winners",
        np.bincount(scores[confident].argmin(1), minlength=3),
    )
    fz = np.load(args.out / "features.npz")
    x, names = fz["x"], fz["names"].tolist()
    cols = [names.index(k) for k in ("area", "aspect", "span")]
    a = x[:, cols].copy()
    a[:, [0, 2]] = np.log(a[:, [0, 2]])
    mean = features_by_id(a[train], label[train])
    area, sx, sy, *_ = geometry(M > 127)
    shape = np.empty((1025, 3, 2))
    shape[d, s] = np.column_stack([np.log(area / 4096), np.log(sy / sx)])
    canvas = np.empty((1025, 3, 3))
    for k, folder in enumerate(["art", "v_home", "sprites"]):
        for j in range(1025):
            with Image.open(f"ext/{folder}/{j + 1}.png") as im:
                alpha = np.asarray(im.convert("RGBA").getchannel("A"))
            ar, sx, sy, *_ = geometry(alpha[None] > 127)
            h, w = alpha.shape
            canvas[j, k] = np.log([ar[0] / (w * h), sx[0] / w, sy[0] / h])
    design = shape[dex[1:] - 1].reshape(1025, -1)
    native = canvas[dex[1:] - 1].reshape(1025, -1)
    hw = pd.read_csv("ext/pokemon.csv").set_index("id").loc[dex[1:], ["height", "weight"]]
    fld = np.random.default_rng(314).permutation(1025) % 5
    y = mean[1:][trusted[1:]]
    for name, data in [
        ("cropped", design),
        ("+native", np.c_[design, native]),
        ("+native+physical", np.c_[design, native, np.log(hw)]),
    ]:
        xmat = np.c_[np.ones(len(data)), data]
        pred = np.zeros_like(mean[1:])
        for k in range(5):
            tr = (fld != k) & trusted[1:]
            pred[fld == k] = xmat[fld == k] @ np.linalg.lstsq(xmat[tr], mean[1:][tr], rcond=None)[0]
        print(
            "species-disjoint R2 area/aspect/span",
            name,
            1 - ((pred[trusted[1:]] - y) ** 2).mean(0) / y.var(0),
        )
        if name == "+native":
            # test whether the original, uncropped artwork dimensions adjust CNN candidate odds
            z = np.load(args.out / "probs.npz")
            cand, p = z["ids"][hold], z["p"][hold]
            delta = a[hold, None] - pred[cand - 1]
            invcov = np.linalg.inv(np.cov((a[train] - mean[label[train]]).T))
            evidence = -0.5 * np.einsum("nki,ij,nkj->nk", delta, invcov, delta)
            scores2 = np.stack([np.log(p.clip(1e-20)), evidence], axis=2).astype(float)
            rank = (cand == label[hold, None]).argmax(1)
            inside = (cand == label[hold, None]).any(1)
            fold = np.random.default_rng(533).permutation(len(hold)) % 2
            for k in range(2):
                fit, test = (fold != k) & inside, fold == k
                v = scores2[fit]
                true = v[np.arange(len(v)), rank[fit]]

                def loss(theta):
                    logits = v @ theta
                    grad = (softmax(logits, axis=1)[:, :, None] * v).sum(1) - true
                    return (logsumexp(logits, axis=1) - true @ theta).mean(), grad.mean(0)

                param = minimize(loss, [1.7, 0], jac=True, bounds=[(0.5, 4), (0, 3)]).x
                pred_id = cand[test, (scores2[test] @ param).argmax(1)]
                ok, old = pred_id == label[hold[test]], cand[test, 0] == label[hold[test]]
                print(
                    "original canvas rerank fold",
                    k,
                    "weights, fixed/broken",
                    np.round(param, 4),
                    np.sum(ok & ~old),
                    np.sum(old & ~ok),
                )
    source = scores.argmin(1)
    real = a[hold] - mean[label[hold]]
    expected = (shape - shape.mean(1, keepdims=True))[dex[label[hold]] - 1, source]
    for group, sel in [("all", np.ones(len(hold), bool)), ("confident", confident)]:
        print(
            group,
            "within-species source-shape association for area/aspect",
            [spearmanr(real[sel, j], expected[sel, j]).statistic for j in (0, 1)],
        )


if __name__ == "__main__":
    main()
