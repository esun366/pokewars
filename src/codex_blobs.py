"""Test real-image shape and interior profiles as specialists for the three named groups."""

import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import softmax

GROUPS = ([100, 101, 577], [963, 964], [841, 842])


def profiles(img, feature, names):
    # center on the silhouette, sample to its area-equivalent radius, pool over angle
    fg, bg, area, cx, cy = (
        feature[:, names.index(k), None, None]
        for k in ("foreground", "background", "area", "cx", "cy")
    )
    scale = np.sqrt(area * 1024 / np.pi)
    r = np.linspace(0.06, 2.15, 24)[None, :, None] * scale
    phi = 2 * np.pi * np.arange(64)[None, None, :] / 64
    y, x = cy + r * np.sin(phi), cx + r * np.cos(phi)
    smooth = ndimage.gaussian_filter(img.astype("f"), (0, 0.65, 0.65), mode="nearest")
    signal = ((bg - smooth) / np.maximum(1, bg - fg)).clip(-0.6, 1.6)
    polar = ndimage.map_coordinates(
        signal,
        [np.broadcast_to(np.arange(len(img))[:, None, None], x.shape), y, x],
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    coeff = np.fft.rfft(polar, axis=2) / 64
    radial = coeff[:, :16, 0].real
    mag = abs(coeff[:, :, 1:7])
    # phases relative to the middle ring preserve asymmetry under rotation and reflection
    phase = (coeff[:, :, 1:5] * coeff[:, 11:12, 1:5].conj()).real
    shape = feature[
        :, [names.index(k) for k in ("area", "span", "aspect", "elongation", "fill", "edge")]
    ]
    return np.column_stack([radial, mag.reshape(len(img), -1), phase.reshape(len(img), -1), shape])


def classifier(x, y, query, nclass):
    # balance the four descriptor blocks before computing the Gaussian kernel
    s = x.std(0).clip(0.005)
    for a, b in [(0, 16), (16, 160), (160, 256), (256, x.shape[1])]:
        s[a:b] *= np.sqrt(b - a)
    x, query = x / s, query / s
    dist = cdist(x, x, "sqeuclidean")
    width = np.median(dist)
    gram = np.exp(-dist / width)
    one = np.eye(nclass)[y]
    alpha = solve(gram + 0.08 * np.eye(len(x)), one - 1 / nclass, assume_a="pos")
    return np.exp(-cdist(query, x, "sqeuclidean") / width) @ alpha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    opt = ap.parse_args()
    c = np.load("cache.npz")
    imgs = c["imgs"]
    label = np.zeros(len(imgs), int)
    lab = c["id1"] > 0
    for s in ("1", "2"):
        label[c["tr" + s][lab]] = c["id" + s][lab]
    hold = np.load("split.npz")["hold_img"]
    train = np.setdiff1d(np.flatnonzero(label), hold)
    z = np.load(opt.out / "probs.npz")
    top, prob = z["ids"], z["p"]
    f = np.load(opt.out / "features.npz")
    features, names = f["x"], f["names"].tolist()
    mp = np.load("mapping.npz")
    inv = np.zeros(1026, int)
    inv[mp["dex"]] = mp["anon"]
    raw = top[hold, 0] == label[hold]
    post = prob[hold].copy() ** 2
    rng = np.random.default_rng(239)
    folds = rng.permutation(len(hold)) % 2
    for dex in GROUPS:
        group = inv[dex]
        tr = train[np.isin(label[train], group)]
        candidate = np.isin(top[hold], group)
        eligible = (candidate.sum(1) >= 2) & ((prob[hold] * candidate).sum(1) > 0.01)
        true_group = np.isin(label[hold], group)
        ix = np.union1d(hold[eligible], hold[true_group])

        def extract(ix):
            return np.concatenate(
                [
                    profiles(imgs[j], features[j], names)
                    for j in np.array_split(ix, max(1, (len(ix) + 255) // 256))
                ]
            )

        x, q = extract(tr), extract(ix)
        y = np.argmax(label[tr, None] == group, axis=1)
        classes = len(group)
        # calibrate specialist scores on out-of-fold training images
        trfold = rng.permutation(len(tr)) % 5
        oof = np.zeros((len(tr), classes))
        for i in range(5):
            k = trfold != i
            oof[~k] = classifier(x[k], y[k], x[~k], classes)
        grid = np.arange(1, 17) * 0.75
        losses = [-np.log(softmax(oof * t, axis=1)[np.arange(len(tr)), y]).mean() for t in grid]
        score = classifier(x, y, q, classes) * grid[np.argmin(losses)]
        corr = (
            group[score[np.searchsorted(ix, hold[true_group])].argmax(1)] == label[hold[true_group]]
        )
        cc = prob[hold[true_group]] * candidate[true_group]
        base = top[hold[true_group], cc.argmax(1)] == label[hold[true_group]]
        print(
            dex,
            "training, eligible, held true group",
            len(tr),
            eligible.sum(),
            true_group.sum(),
            "specialist/CNN conditional correct",
            corr.sum(),
            base.sum(),
            "specialist fixed/broke",
            (corr & ~base).sum(),
            (base & ~corr).sum(),
        )
        qi = np.flatnonzero(eligible)
        raw_cond = prob[hold[qi]] ** 2
        raw_cond *= candidate[qi]
        mass = raw_cond.sum(1, keepdims=True)
        raw_cond /= mass
        mapping = (top[hold[qi], :, None] == group).argmax(2)
        expert = np.take_along_axis(score[np.searchsorted(ix, hold[qi])], mapping, axis=1)
        chosen = label[hold[qi], None] == top[hold[qi]]
        cond_true = np.isin(label[hold[qi]], group) & chosen.any(1)
        weights = []
        for i in (0, 1):
            test = folds[qi] == i
            fit = ~test & cond_true
            mixes = [0, 0.25, 0.5, 0.75, 1]

            def blend(w):
                joint = (1 - w) * np.log(raw_cond.clip(1e-20)) + w * expert
                return softmax(np.where(candidate[qi], joint, -np.inf), axis=1)

            losses = [-np.log((blend(w)[fit] * chosen[fit]).sum(1)).mean() for w in mixes]
            weight = mixes[np.argmin(losses)]
            pp = blend(weight) * mass
            post[qi[test]] = np.where(candidate[qi[test]], pp[test], post[qi[test]])
            weights.append(weight)
        print("cross-fit conditional blend weights", weights)
    pred = top[hold, post.argmax(1)] == label[hold]
    print("all images fixed, broken, acc", (pred & ~raw).sum(), (~pred & raw).sum(), pred.mean())
    # per-image odds ratio for the validation-only sensitivity check in codex_pairs.py
    odds = np.ones_like(prob)
    odds[hold] = post / np.maximum(prob[hold] ** 2, 1e-30)
    np.save(opt.out / "blob_odds.npy", odds)


if __name__ == "__main__":
    main()
