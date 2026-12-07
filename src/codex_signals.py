"""Measure identity signals on the official local split. Use codex_cache.py first."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codex_cache import geometry


def correlation(a, b):
    return np.corrcoef(a, b)[0, 1]


def features_by_id(x, labels, classes=1026):
    count = np.maximum(1, np.bincount(labels, minlength=classes))
    return np.stack([np.bincount(labels, v, classes) / count for v in x.T], axis=1)


def structure(c, label, train, hold, top, prob):
    rng = np.random.default_rng(41)
    l, r, tl, tr = [c[k] for k in ("tr1", "tr2", "te1", "te2")]
    lab = c["id1"] > 0
    known = np.flatnonzero(label)
    print("index ranges", [(v.min(), v.max(), len(np.unique(v))) for v in [l, r, tl, tr]])
    print(
        "train/test overlap",
        len(np.intersect1d(np.r_[l, r], np.r_[tl, tr])),
        "unique test",
        len(np.unique(np.r_[tl, tr])),
        "test indices equal slot offset + row",
        all(np.all(np.diff(v) == 1) for v in [tl, tr]),
    )
    print("pooled labeled unique index/id r", correlation(known, label[known]))
    for name, index, y in [
        ("train first discovery left", known[known <= l.max()], label[known[known <= l.max()]]),
        ("train first discovery right", known[known > l.max()], label[known[known > l.max()]]),
        ("train row left", np.flatnonzero(lab), c["id1"][lab]),
        ("train row right", np.flatnonzero(lab), c["id2"][lab]),
        ("test left (inferred)", tl, top[tl, 0]),
        ("test right (inferred)", tr, top[tr, 0]),
    ]:
        groups = np.array_split(np.arange(len(y)), 20)

        def blocks(v):
            return np.std([v[g].mean() for g in groups])

        perm = np.array([blocks(rng.permutation(y)) for _ in range(99)])
        null_eq = (np.bincount(y) * (np.bincount(y) - 1)).sum() / (len(y) * (len(y) - 1))
        print(
            name,
            "corr, block mean SD/null 95%, neighbor same/null, max |lag r|",
            np.round(
                [
                    correlation(index, y),
                    blocks(y),
                    np.quantile(perm, 0.95),
                    np.mean(y[1:] == y[:-1]),
                    null_eq,
                    max(abs(correlation(y[k:], y[:-k])) for k in (1, 2, 4, 8, 16, 64)),
                ],
                5,
            ),
        )
    j = np.searchsorted(train, hold)
    a, b = train[(j - 1).clip(0)], train[j.clip(max=len(train) - 1)]
    nn = np.where(abs(a - hold) <= abs(b - hold), a, b)
    print(
        "nearest other labeled index hits, hits on CNN errors, n",
        (label[nn] == label[hold]).sum(),
        ((label[nn] == label[hold]) & (top[hold, 0] != label[hold])).sum(),
        len(hold),
    )
    # these are diagnostics for training images, which can occur on both sides and recur
    ix = np.arange(len(label))
    slot = (ix > l.max()).astype(int)
    block = np.zeros(len(ix), int)
    for side in (0, 1):
        cuts = np.quantile(train[slot[train] == side], np.arange(1, 10) / 10)
        block[slot == side] = np.searchsorted(cuts, ix[slot == side])
    count_l = np.bincount(l, minlength=len(ix))
    count_r = np.bincount(r, minlength=len(ix))
    role = count_l * (1 + count_r.max()) + count_r
    raw = top[hold, 0] == label[hold]
    for name, value in [
        ("first-discovery column", slot),
        ("column and block", 10 * slot + block),
        ("appearance counts by side", role),
        ("counts, column and block", 20 * role + 10 * slot + block),
    ]:
        # estimate the feature's likelihood in each of 32 contiguous anonymous-ID bins
        bins = (label[train] - 1) * 32 // 1025
        cnt = np.ones((int(value[train].max() + 1), 32))
        np.add.at(cnt, (value[train], bins), 1)
        lik = cnt / cnt.sum(0)
        q = prob[hold] ** 1.7 * lik[value[hold, None], (top[hold].astype(int) - 1) * 32 // 1025]
        correct = top[hold, q.argmax(1)] == label[hold]
        print(
            "training-pool proxy",
            name,
            "acc, fixed/broken",
            correct.mean(),
            np.sum(correct & ~raw),
            np.sum(raw & ~correct),
        )


def paired_features(c, X, names, label, train):
    rng = np.random.default_rng(235)
    cols = [
        names.index(f)
        for f in (
            "background",
            "noise",
            "area",
            "span",
            "aspect",
            "cos2",
            "sin2",
            "cx",
            "cy",
            "grad_x",
            "grad_y",
            "sharpness",
        )
    ]
    print("row features", [names[j] for j in cols])
    x = X[:, cols].astype(float)
    means = features_by_id(x[train], label[train])
    lab = c["id1"] > 0
    for name, a, b in [("labeled", c["tr1"][lab], c["tr2"][lab]), ("test", c["te1"], c["te2"])]:
        l, r = x[a], x[b]
        if name == "labeled":
            l, r = l - means[label[a]], r - means[label[b]]

        def normalized(v):
            return (v - v.mean(0)) / v.std(0)

        l, r = normalized(l), normalized(r)
        print(name, len(l), "Pearson", np.round((l * r).mean(0), 5))
        if name == "test":
            # maximum across all feature pairs against a permutation envelope
            l, r = normalized(rankdata(l, axis=0)), normalized(rankdata(r, axis=0))
            cross = np.abs(l.T @ r) / len(l)
            null = [np.abs(l.T @ r[rng.permutation(len(l))]).max() / len(l) for _ in range(99)]
            print(
                "test max cross-feature rank corr, shuffled 95%, permutation p",
                cross.max(),
                np.quantile(null, 0.95),
                (1 + np.sum(null >= cross.max())) / 100,
            )
            nonlinear = normalized(l * l).T @ normalized(r * r) / len(l)
            print("test max squared rank corr", abs(nonlinear).max())


def density(x, label, train, rows, top):
    means = features_by_id(x[train], label[train])
    z = x[train] - means[label[train]]
    common = z.T @ z / len(z)
    cov = np.tile(common, (len(means), 1, 1))
    for j in np.unique(label[train]):
        v = z[label[train] == j]
        cov[j] = (v.T @ v + 16 * common) / (len(v) + 16)
    inv, det = np.linalg.inv(cov), np.linalg.slogdet(cov)[1]
    out = np.empty_like(top, dtype="f")
    for start in range(0, len(rows), 2048):
        sl = slice(start, start + 2048)
        j = top[sl]
        delta = x[rows[sl], None] - means[j]
        sq = np.einsum("nki,nkij,nkj->nk", delta, inv[j], delta)
        # heavy tails tolerate severe clipping and occlusion
        out[sl] = -0.5 * det[j] - 0.5 * (5 + x.shape[1]) * np.log1p(sq / 5)
    return out


def morphology(X, names, label, train, hold, top, P):
    mz = np.load("masks.npz")
    m = mz["mask"] > 127
    d0, source = mz["dex0"], mz["source"]
    area, sx, sy, elong, *rest = geometry(m)
    masks = np.empty((1025, 3, 3))
    masks[d0, source] = np.column_stack([np.log(area / 4096), np.log(sy / sx), elong])
    mp = np.load("mapping.npz")
    dex = np.zeros(1026, int)
    dex[mp["anon"]] = mp["dex"]
    trusted = np.isin(dex[1:], np.load("trust.npz")["dex"])
    geom = X[:, [names.index(n) for n in ("area", "span", "aspect", "elongation")]].copy()
    geom[:, :2] = np.log(geom[:, :2].clip(1e-5))
    mn = features_by_id(geom[train], label[train])[1:]
    meta = pd.read_csv("ext/pokemon.csv").set_index("id").loc[dex[1:]]
    hw = np.log(meta[["height", "weight"]].to_numpy())
    mask = masks[dex[1:] - 1]
    for j, nm, k in [
        (0, "log area", 0),
        (1, "log span", 0),
        (2, "log aspect", 1),
        (3, "elongation", 2),
    ]:
        y = mn[trusted, j]
        print(
            nm,
            "species Spearman height,weight,art,HOME,front",
            np.round([spearmanr(y, z[trusted]).statistic for z in [*hw.T, *mask[:, :, k].T]], 3),
        )
    # species-disjoint prediction controls for morphology without assigning each image a source
    base = np.c_[np.ones(len(mask)), mask.reshape(len(mask), -1)]
    fold = np.random.default_rng(316).permutation(len(mask)) % 5

    def predict_species(design):
        pred = np.empty_like(mn)
        for k in range(5):
            fit, test = trusted & (fold != k), fold == k
            beta = np.linalg.lstsq(design[fit], mn[fit], rcond=None)[0]
            pred[test] = design[test] @ beta
        return pred

    physical, shape, both = [
        predict_species(d) for d in (np.c_[base[:, 0], hw], base, np.c_[base, hw])
    ]
    for title, pred in [
        ("height/weight", physical),
        ("masks", shape),
        ("masks+height/weight", both),
    ]:
        print(
            "species-disjoint R2",
            title,
            np.round(1 - ((pred[trusted] - mn[trusted]) ** 2).mean(0) / mn[trusted].var(0), 4),
        )
    ht = label[hold]
    inside = (top[hold] == ht[:, None]).any(1)
    p = P[hold].clip(1e-12)
    logits = np.log(p)
    rank = (top[hold] == ht[:, None]).argmax(1)
    rawcorrect = top[hold, 0] == ht
    snr = X[hold, names.index("snr")]
    noisy = snr <= np.quantile(snr, 0.1)
    blobs = np.isin(dex[ht], [100, 101, 577, 963, 964, 841, 842])
    print(
        "baseline",
        len(ht),
        rawcorrect.sum(),
        noisy.sum(),
        rawcorrect[noisy].mean(),
        blobs.sum(),
        rawcorrect[blobs].mean(),
        "top20 coverage",
        inside.mean(),
    )
    for group in ([100, 101, 577], [963, 964], [841, 842]):
        print(
            "species group",
            group,
            "held counts and base errors",
            [
                (int(i), int(np.sum(dex[ht] == i)), int(np.sum((dex[ht] == i) & ~rawcorrect)))
                for i in group
            ],
            "mean area,span,aspect",
            np.round(
                np.stack(
                    [
                        np.median(
                            np.c_[np.exp(geom[:, :2]), geom[:, 2]][train[dex[label[train]] == i]],
                            axis=0,
                        )
                        for i in group
                    ]
                ),
                3,
            ),
        )
    qualitycols = [names.index(n) for n in ("texture", "sharpness", "foreground", "noise")]
    sourcepred = [np.vstack([np.zeros((1, 4)), a]) for a in [physical, shape, both]]
    common = np.cov((geom[train] - mn[label[train] - 1]).T)

    def global_likelihood(mu):
        delta = geom[hold, None] - mu[top[hold]]
        return -0.5 * np.einsum("nki,ij,nkj->nk", delta, np.linalg.inv(common), delta)

    evidence = {
        key: global_likelihood(m) for key, m in zip(("physical", "source", "both"), sourcepred)
    }
    row_fold = np.random.default_rng(71).permutation(len(ht)) % 2

    # only images in top-20 can inform the conditional odds; accuracy counts every image
    def evaluate(key, score):
        adjusted = logits.copy()
        weights = []
        loss_all = []
        for k in range(2):
            fit = (row_fold != k) & inside
            test = row_fold == k
            vals = np.stack([logits[fit], score[fit]], axis=2).astype(float)
            truth = vals[np.arange(len(vals)), rank[fit]]

            def loss(theta):
                z = vals @ theta
                g = (softmax(z, axis=1)[:, :, None] * vals).sum(1) - truth
                return (logsumexp(z, axis=1) - truth @ theta).mean(), g.mean(0)

            best = minimize(
                loss, [1.7, 0], jac=True, method="L-BFGS-B", bounds=[(0.5, 4), (0, 3)]
            ).x
            weights.append(np.round(best, 3).tolist())
            adjusted[test] = best[0] * logits[test] + best[1] * score[test]
            valid = test & inside
            loss_all.extend(logsumexp(adjusted[valid], axis=1) - adjusted[valid, rank[valid]])
        pred = top[hold, adjusted.argmax(1)] == ht
        print(
            "rerank",
            key,
            "weights",
            weights,
            "fixed/broke",
            np.sum(pred & ~rawcorrect),
            np.sum(~pred & rawcorrect),
            "all/noisiest/blobs",
            np.round([pred.mean(), pred[noisy].mean(), pred[blobs].mean()], 5),
            "conditional log loss",
            np.mean(loss_all),
        )

    evaluate("CNN", np.zeros_like(logits))
    for key, value in evidence.items():
        evaluate(key, value)
    for key, f in [
        ("empirical_geometry", geom),
        ("interior", X[:, qualitycols]),
        ("geometry_interior", np.column_stack([geom, X[:, qualitycols]])),
    ]:
        score = density(f.astype(float), label, train, hold, top[hold])
        evaluate(key, score)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    c = np.load("cache.npz")
    f, p = np.load(args.out / "features.npz"), np.load(args.out / "probs.npz")
    X, names, top, P = f["x"], f["names"].tolist(), p["ids"], p["p"]
    label = np.zeros(len(X), int)
    lab = c["id1"] > 0
    for s in ("1", "2"):
        label[c["tr" + s][lab]] = c["id" + s][lab]
    hold = np.load("split.npz")["hold_img"]
    train = np.setdiff1d(np.flatnonzero(label), hold)
    structure(c, label, train, hold, top, P)
    paired_features(c, X, names, label, train)
    morphology(X, names, label, train, hold, top, P)


if __name__ == "__main__":
    main()
