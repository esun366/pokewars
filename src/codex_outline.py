"""Rescore uncertain identities by fitting source masks to the observed silhouette on CPU."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.special import logsumexp
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codex_cache import model_probabilities


MODELS = ("probs_s191_split_locfit2.npz", "probs_s151_split_locr6.npz")
CANDIDATES = 4


def observed_mask(raw):
    image = raw.astype("f")
    specks = (image == 25) | (image == 245)
    image = np.where(specks, ndimage.median_filter(image, size=(1, 3, 3)), image)
    smooth = ndimage.gaussian_filter(image, (0, 0.7, 0.7))
    low, high = np.quantile(smooth, [0.08, 0.85], axis=(1, 2), keepdims=True)
    for _ in range(4):
        inside = smooth < (low + high) / 2
        low = (smooth * inside).sum((1, 2), keepdims=True) / inside.sum((1, 2), keepdims=True)
        high = (smooth * ~inside).sum((1, 2), keepdims=True) / (~inside).sum((1, 2), keepdims=True)
    dark = (high - smooth) / np.maximum(high - low, 1)
    return torch.from_numpy(np.clip(dark, -0.35, 1.35).astype("f"))


def moments(mask):
    n, h, w = mask.shape
    x = (torch.arange(w) + 0.5) * (2 / w) - 1
    y = (torch.arange(h) + 0.5) * (2 / h) - 1
    p = mask / mask.sum((1, 2))[:, None, None].clamp_min(1e-6)
    cx = (p * x).sum((1, 2))
    cy = (p * y[:, None]).sum((1, 2))
    r2 = (p * (x.square() + y[:, None].square())).sum((1, 2)) - cx.square() - cy.square()
    return torch.stack((cx, cy), dim=1), r2.clamp_min(1e-4)


def draw(mask, center, flip, params):
    x, y, angle, log_size, stretch = params.T
    a = angle.cos()
    b = angle.sin()
    ix = flip * torch.exp(-log_size - stretch)
    iy = torch.exp(-log_size + stretch)
    theta = torch.stack(
        (ix*a, ix*b, center[:, 0] - ix*(a*x+b*y),
         -iy*b, iy*a, center[:, 1] - iy*(-b*x+a*y)), dim=1
    ).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, (len(mask), 1, 32, 32), align_corners=False)
    return F.grid_sample(mask[:, None], grid, align_corners=False)[:, 0]


def error(alpha, target, occlusion):
    err = (alpha - target).square().sum((1, 2))
    if occlusion:
        benefit = alpha * (alpha - 2 * target)
        gain = F.avg_pool2d(benefit[:, None], 7, 1) * 49
        err = err - (gain.amax((1, 2, 3)) - 3).clamp_min(0)
    return err


def fit(target, templates, extended):
    # one continuous pose fit per source and mirror direction
    tx, tr = moments((target > 0.5).float())
    center, radius = moments(templates)
    scale = (tr / radius).sqrt().clamp(0.50, 1.55).log()
    target, templates, center, tx, scale = [
        v.repeat_interleave(2, 0) for v in (target, templates, center, tx, scale)
    ]
    flip = torch.tensor([1, -1]).repeat(len(center) // 2)
    n = len(center)
    best = torch.full((n,), torch.inf)
    params = torch.zeros(n, 5)
    for angle in range(-60, 61, 15):
        pose = torch.column_stack((tx, torch.full((n,), np.deg2rad(angle)), scale,
                                   torch.zeros(n))).float()
        loss = error(draw(templates, center, flip, pose), target, extended)
        params = torch.where((loss < best)[:, None], pose, params)
        best = torch.minimum(loss, best)
    params.requires_grad_()
    optim = torch.optim.Adam([params], lr=0.018)
    for step in range(30):
        if step == 16:
            optim.param_groups[0]["lr"] = 0.006
        stretch = params[:, 4].clamp(-0.4, 0.4) if extended else params[:, 4] * 0
        pose = torch.column_stack((params[:, :4], stretch))
        loss = error(draw(templates, center, flip, pose), target, extended)
        loss = loss + 9 * stretch.square()
        best = torch.minimum(best, loss.detach())
        optim.zero_grad()
        loss.sum().backward()
        optim.step()
    return best.reshape(-1, 2).amin(1).numpy()


def source_masks():
    z = np.load("masks2.npz")
    dex0, mask = z["dex0"], z["mask"]
    mapping = np.load("mapping.npz")
    row = np.zeros(1025, dtype=int)
    row[mapping["dex"] - 1] = mapping["anon"]
    trusted = np.isin(dex0 + 1, np.load("trust.npz")["dex"])
    groups = {j: np.flatnonzero(trusted & (row[dex0] == j)) for j in row}
    mask = ndimage.gaussian_filter(mask.astype("f") / 255, (0, 1.7, 1.7))
    return groups, torch.from_numpy(mask)


def outline_scores(raw, ids, groups, masks, extended):
    target = observed_mask(raw)
    owner, source = [], []
    for i, species in enumerate(ids.ravel()):
        source.extend(groups[species])
        owner.extend([i] * len(groups[species]))
    owner = np.asarray(owner)
    losses = np.full(ids.size, np.inf)
    for start in range(0, len(owner), 32):
        sl = slice(start, start + 32)
        targets = target[owner[sl] // ids.shape[1]]
        loss = fit(targets, masks[source[sl]], extended)
        np.minimum.at(losses, owner[sl], loss)
    return losses.reshape(ids.shape)


def evaluate(ids, prob, truth, costs):
    inside = (ids == truth[:, None]).any(1)
    folds = np.arange(len(ids)) % 2
    base = ids[:, 0] == truth
    logits = 2 * np.log(prob.clip(1e-30))
    print(f"control {base.sum()}/{len(ids)}  true identity in top four {inside.sum()}", flush=True)
    for name, cost in costs.items():
        pred = np.empty(len(ids), dtype=int)
        scales = []
        for fold in (0, 1):
            fit_rows = (folds != fold) & inside
            test_rows = folds == fold
            choices = [0, 0.01, 0.03, 0.1, 0.3, 1, 3]
            loss = []
            for s in choices:
                z = logits[fit_rows] - s * cost[fit_rows]
                y = ids[fit_rows] == truth[fit_rows, None]
                loss.append((logsumexp(z, axis=1) - z[y]).mean())
            scale = choices[np.argmin(loss)]
            scores = logits[test_rows] - scale * cost[test_rows]
            pred[test_rows] = ids[test_rows, scores.argmax(1)]
            scales.append(scale)
        ok = pred == truth
        print(f"{name} weights {scales} correct {ok.sum()}/{len(ok)} "
              f"fixed {(ok & ~base).sum()} broke {(base & ~ok).sum()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--scores", type=Path, help="optional file for the held-out fit results")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(9401)
    c = np.load("cache.npz")
    h = np.load("split.npz")["hold_img"]
    p = sum(model_probabilities(path)[h].astype("f") for path in MODELS) / len(MODELS)
    p[:, 0] = 0
    ids = np.argpartition(-p, CANDIDATES, axis=1)[:, :CANDIDATES]
    ids = np.take_along_axis(ids, np.argsort(-np.take_along_axis(p, ids, axis=1)), axis=1)
    prob = np.take_along_axis(p, ids, axis=1)
    groups, masks = source_masks()
    trusted = np.array([False] + [len(groups[j]) > 0 for j in range(1, 1026)])
    eligible = (prob[:, 0] < 5 * prob[:, 1]) & trusted[ids].all(1)
    order = rng.permutation(np.flatnonzero(eligible))[:args.n]
    ids, prob, ix = ids[order], prob[order], h[order]
    print(f"gate {eligible.sum()}/{len(h)}; evaluating {len(ix)}", flush=True)
    raw = c["imgs"][ix]
    costs = {}
    for name, extended in [("isotropic", False), ("stretch + occlusion", True)]:
        costs[name] = outline_scores(raw, ids, groups, masks, extended)
        print(f"fit {name} median best loss {np.median(costs[name].min(1)):.2f}", flush=True)
    lab = c["id1"] > 0
    true = np.zeros(1 + max(c["tr1"].max(), c["tr2"].max()), dtype=int)
    for side in ("1", "2"):
        idx = c["tr" + side][lab]
        true[idx] = c["id" + side][lab]
    evaluate(ids, prob, true[ix], costs)
    if args.scores:
        np.savez(args.scores, img=ix, ids=ids, prob=prob, truth=true[ix],
                 isotropic=costs["isotropic"], extended=costs["stretch + occlusion"])


if __name__ == "__main__":
    main()
