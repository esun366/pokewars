"""Train and validate a local image-to-matchup model using the official course ZIP."""

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp, softmax


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "course-data.zip"
CACHE = ROOT / "data" / "visual-features-v1.npy"
SEED = 3780
BATCH = 512
START = time.monotonic()


def log(message):
    print(f"[{time.monotonic() - START:6.1f}s] {message}", flush=True)


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def describe_images(pixels):
    """Align noisy silhouettes, then measure their brightness, edges and spectrum."""
    n = len(pixels)
    small = pixels.astype(np.float32).reshape(n, 16, 2, 16, 2).mean(axis=(2, 4))
    border = np.concatenate((small[:, 0], small[:, -1], small[:, 1:-1, 0], small[:, 1:-1, -1]), axis=1)
    background = np.median(border, axis=1)[:, None, None]
    shape = (background - small) * np.where(background > 127.5, 1, -1).astype(np.float32)
    weight = np.maximum(shape - 15, 0) ** 2
    axis = np.arange(16, dtype=np.float32)
    total = weight.sum(axis=(1, 2)) + 1
    cx = (weight.sum(axis=1) @ axis + 7.5) / total
    cy = (weight.sum(axis=2) @ axis + 7.5) / total
    radius = ((weight.sum(axis=1) * (axis - cx[:, None])**2).sum(axis=1) +
              (weight.sum(axis=2) * (axis - cy[:, None])**2).sum(axis=1)) / total
    scale = np.clip(np.sqrt(radius) / 4.3, .70, 1.40)
    x = np.clip(cx[:, None] + scale[:, None] * (axis - 7.5), 0, 14.9999)
    y = np.clip(cy[:, None] + scale[:, None] * (axis - 7.5), 0, 14.9999)
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = (x - ix).astype(np.float32)[:, None, :], (y - iy).astype(np.float32)[:, :, None]
    idx = np.arange(n)[:, None, None]
    ix, iy = ix[:, None, :], iy[:, :, None]
    aligned = ((1 - dy) * ((1 - dx) * shape[idx, iy, ix] + dx * shape[idx, iy, ix + 1]) +
               dy * ((1 - dx) * shape[idx, iy + 1, ix] + dx * shape[idx, iy + 1, ix + 1]))
    gy, gx = np.gradient(aligned, axis=(1, 2))
    edges = []
    for angle in np.arange(8) * np.pi / 4:
        response = np.maximum(np.cos(angle) * gx + np.sin(angle) * gy, 0)
        edges.append(response.reshape(n, 4, 4, 4, 4).mean(axis=(2, 4)))
    spectrum = np.log1p(np.abs(np.fft.rfft2(aligned))[:, :8, :8])
    spectrum -= spectrum.mean(axis=(1, 2), keepdims=True)
    blocks = [aligned, np.stack(edges, axis=1), spectrum]
    return np.concatenate([unit_rows(b.reshape(n, -1)) for b in blocks], axis=1).astype(np.float32)


def read_tables(archive):
    prefix = next(n[:-len("train.csv")] for n in archive.namelist() if n.endswith("/train.csv"))
    train, test, sample = [pd.read_csv(archive.open(prefix + name)) for name in
                           ("train.csv", "test.csv", "sample_submission.csv")]
    all_paths = pd.concat([train, test], ignore_index=True)[["noisy_image1", "noisy_image2"]]
    codes, names = pd.factorize(all_paths.to_numpy().ravel())
    return prefix, train, sample, codes.reshape(-1, 2), names


def load_data():
    with zipfile.ZipFile(ARCHIVE) as archive:
        prefix, train, sample, pairs, names = read_tables(archive)
        if not CACHE.exists():
            log(f"Extracting features from {len(names):,} unique PNGs")
            temp = CACHE.with_suffix(".partial.npy")
            out = np.lib.format.open_memmap(temp, "w+", np.float32, (len(names), 448))
            for start in range(0, len(names), BATCH):
                images = []
                for name in names[start:start + BATCH]:
                    with Image.open(io.BytesIO(archive.read(prefix + name))) as im:
                        images.append(np.asarray(im.convert("L")))
                out[start:start + len(images)] = describe_images(np.stack(images))
                if start and start % (100 * BATCH) == 0:
                    log(f"Processed {start:,} images")
            del out
            temp.replace(CACHE)
    labels = train[["pokemon_id1", "pokemon_id2"]].fillna(-1).to_numpy(dtype=int)
    features = np.load(CACHE, mmap_mode="r")
    if features.shape != (len(names), 448):
        raise ValueError("Feature cache does not match the course archive")
    return features, pairs[:len(train)], labels, train.result.to_numpy(), pairs[len(train):], sample


def project(x, model):
    base = (x - model["feature_mean"]) @ model["whitener"]
    base = unit_rows(base)
    kernels = np.exp(5 * (base @ model["landmarks"].T - 1))
    return np.concatenate((base, kernels), axis=1)


def train_recognizer(features, image_ids, labels, rng):
    # Reserve independent labeled images to calibrate the probability estimates.
    order = rng.permutation(len(image_ids))
    calibration, train = order[:4000], order[4000:]
    fit_sample = features[image_ids[train[:12000]]]
    mean = fit_sample.mean(axis=0)
    centered = fit_sample - mean
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered / len(centered))
    whitener = vectors[:, -192:] / np.sqrt(eigenvalues[-192:] + .0006)
    model = {"feature_mean": mean, "whitener": whitener}
    model["landmarks"] = unit_rows(centered[:1536] @ whitener)
    classes, y = np.unique(labels, return_inverse=True)
    model["classes"] = classes
    width = 192 + len(model["landmarks"])
    gram = np.eye(width, dtype=np.float32) * .12
    sums = np.zeros((len(classes), width), dtype=np.float32)

    def accumulate(indices):
        for start in range(0, len(indices), 2048):
            rows = indices[start:start + 2048]
            z = project(features[image_ids[rows]], model)
            gram[:] += z.T @ z
            np.add.at(sums, y[rows], z)

    accumulate(train)
    weights = solve(gram, sums.T, assume_a="pos")
    scores = project(features[image_ids[calibration]], model) @ weights
    correct = scores[np.arange(len(calibration)), y[calibration]]
    def calibration_loss(log_temperature):
        temperature = np.exp(log_temperature)
        return np.mean(logsumexp(scores / temperature, axis=1) - correct / temperature)
    optimum = minimize_scalar(calibration_loss, bounds=(-8, 0), method="bounded")
    model["temperature"] = np.float32(np.exp(optimum.x))
    log(f"Calibration image accuracy {(scores.argmax(axis=1) == y[calibration]).mean():.1%}")
    accumulate(calibration)
    model["weights"] = solve(gram, sums.T, assume_a="pos")
    return model


def fit_matchups(classes, labels, result):
    # Fit low-rank log-odds from observed pairs, including the complementary outcome
    # with roles reversed. Pseudocounts keep wins of exactly zero or one finite.
    left, right = np.searchsorted(classes, labels).T
    odds = np.log((result * 102.4 + .5) / ((10 - result) * 102.4 + .5))
    size = len(classes)
    target = np.zeros((size, size), np.float32)
    counts = np.zeros_like(target)
    np.add.at(target, (left, right), odds)
    np.add.at(target, (right, left), -odds)
    np.add.at(counts, (left, right), 1)
    np.add.at(counts, (right, left), 1)
    known = counts > 0
    target /= np.maximum(counts, 1)
    # Alternating ridge regressions over the observed entries of each row/column.
    rank = 24
    factors = np.random.default_rng(SEED).normal(0, .25, (size, rank)).astype(np.float32)
    penalty = np.eye(rank, dtype=np.float32) * 13
    neighbors = [np.flatnonzero(row) for row in known]
    def update(other, response):
        result_factors = np.empty_like(other)
        for i, observed in enumerate(neighbors):
            x = other[observed]
            result_factors[i] = solve(x.T @ x + penalty, x.T @ response[i, observed], assume_a="pos")
        return result_factors
    for _ in range(15):
        first = update(factors, target)
        factors = update(first, target.T)
    logits = first @ factors.T
    return (10 * expit((logits - logits.T) * .5)).astype(np.float32)


def fit(features, pairs, ids, result):
    labeled = (ids >= 0).all(axis=1)
    image_ids, indices = np.unique(pairs[labeled].ravel(), return_index=True)
    image_labels = ids[labeled].ravel()[indices]
    log(f"Fitting image recognizer on {len(image_ids):,} labeled images")
    model = train_recognizer(features, image_ids, image_labels, np.random.default_rng(SEED))
    log(f"Learning matchup scores from {labeled.sum():,} labeled battles")
    model["matchups"] = fit_matchups(model["classes"], ids[labeled], result[labeled])
    return model


def predict(model, features, pairs, labels=None):
    images, inverse = np.unique(pairs.ravel(), return_inverse=True)
    left, right = inverse.reshape(-1, 2).T
    # Average over the complete identity probabilities, including uncertain images.
    probabilities = np.empty((len(images), len(model["classes"])), np.float32)
    for start in range(0, len(images), 1024):
        selected = images[start:start + 1024]
        z = project(features[selected], model)
        probabilities[start:start + len(selected)] = softmax((z @ model["weights"]) / model["temperature"], axis=1)
    predictions = np.empty(len(pairs), np.float32)
    for start in range(0, len(pairs), 1024):
        take = slice(start, start + 1024)
        predictions[take] = ((probabilities[left[take]] @ model["matchups"]) * probabilities[right[take]]).sum(axis=1)
    if labels is not None:
        recognized = model["classes"][probabilities.argmax(axis=1)][inverse].reshape(-1, 2)
        known = labels >= 0
        log(f"Held-out Pokémon recognition accuracy {(recognized[known] == labels[known]).mean():.1%}")
    return np.clip(predictions, 0, 10)


def main():
    features, pairs, labels, result, test, sample = load_data()
    valid = np.random.default_rng(SEED).choice(len(pairs), 8000, replace=False)
    held_images = np.unique(pairs[valid])
    train = ~np.isin(pairs, held_images).any(axis=1)
    assert not np.intersect1d(pairs[train], held_images).size
    log(f"Validation split: {train.sum():,} training pairs, {len(valid):,} validation pairs")
    model = fit(features, pairs[train], labels[train], result[train])
    predictions = predict(model, features, pairs[valid], labels[valid])
    rmse = np.mean((predictions - result[valid])**2)**.5
    constant = np.mean((result[train].mean() - result[valid])**2)**.5
    log(f"Held-out RMSE {rmse:.5f}; constant {constant:.5f}; competition formula {100 * (1-rmse/4.382900214041612):.3f}")
    model = fit(features, pairs, labels, result)
    np.savez(ROOT / "model.npz", **model)
    sample["result"] = predict(model, features, test)
    expected = [f"test-{i:06d}" for i in range(80000)]
    assert sample.columns.tolist() == ["row_id", "result"] and sample.row_id.tolist() == expected
    assert sample.result.between(0, 10).all()
    sample.to_csv(ROOT / "submission_baseline.csv", index=False)
    log(f"Wrote {len(sample):,} predictions to submission_baseline.csv")


if __name__ == "__main__":
    main()
