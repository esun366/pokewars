"""Train an image classifier from scratch and use its probabilities to score each pair."""

import argparse
import io
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from torch import nn

from train import ARCHIVE, ROOT, SEED, fit_matchups, log, read_tables


def load_pixels():
    with zipfile.ZipFile(ARCHIVE) as archive:
        prefix, train, sample, pairs, names = read_tables(archive)
        cache = ROOT / "data" / "pixels.npy"
        if not cache.exists():
            temp = cache.with_suffix(".partial.npy")
            pixels = np.lib.format.open_memmap(temp, "w+", np.uint8, (len(names), 1, 32, 32))
            for i, name in enumerate(names):
                with Image.open(io.BytesIO(archive.read(prefix + name))) as im:
                    pixels[i, 0] = np.asarray(im.convert("L"))
            del pixels
            temp.replace(cache)
    pixels = np.load(cache, mmap_mode="c")
    assert len(pixels) == len(names)
    labels = train[["pokemon_id1", "pokemon_id2"]].fillna(-1).to_numpy(dtype=int)
    return pixels, pairs[:len(train)], labels, train.result.to_numpy(), pairs[len(train):], sample


def image_examples(pairs, labels):
    known = (labels >= 0).all(axis=1)
    images, first = np.unique(pairs[known].ravel(), return_index=True)
    return images, labels[known].ravel()[first]


def conv(cin, cout, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Recognizer(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            conv(1, 32, 5, 2), conv(32, 32), nn.MaxPool2d(2),
            conv(32, 64), conv(64, 64), nn.MaxPool2d(2),
            conv(64, 128), conv(128, 128), nn.Flatten(),
            nn.Linear(128 * 4 * 4, 384, bias=False), nn.BatchNorm1d(384),
            nn.ReLU(inplace=True), nn.Linear(384, classes),
        )

    def forward(self, pixels):
        x = pixels.float() * (1 / 255)
        mean = x.mean((2, 3), keepdim=True)
        # Most sprites contrast with a light background. Normalize the polarity
        # for dark-background images as well.
        x = (x - mean) * torch.where(mean > .5, -1., 1.)
        x = x * torch.rsqrt(x.square().mean((2, 3), keepdim=True) + .0025)
        return self.layers(x.contiguous(memory_format=torch.channels_last))


def train_epoch(net, optimizer, all_pixels, images, targets, device, rng, batch):
    net.train()
    permutation = rng.permutation(len(images))
    for start in range(0, len(images), batch):
        rows = permutation[start:start + batch]
        if len(rows) == 1:
            continue
        x = torch.from_numpy(all_pixels[images[rows]]).to(device)
        y = torch.from_numpy(targets[rows]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(x), y)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def class_scores(net, pixels, images, device, batch):
    net.eval()
    output = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(pixels[images[start:start + batch]]).to(device)
        output.append(net(x).cpu().numpy())
    return np.concatenate(output)


def battle_predictions(net, pixels, pairs, matrix, device, batch):
    images, inverse = np.unique(pairs.ravel(), return_inverse=True)
    logits = class_scores(net, pixels, images, device, batch)
    probabilities = softmax(logits, axis=1)
    first, second = inverse.reshape(-1, 2).T
    predictions = np.empty(len(pairs), np.float32)
    for start in range(0, len(pairs), 1024):
        take = slice(start, start + 1024)
        predictions[take] = ((probabilities[first[take]] @ matrix) * probabilities[second[take]]).sum(axis=1)
    return np.clip(predictions, 0, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device(args.device)
    log(f"Loading images for {device} training")
    pixels, pairs, labels, result, test, sample = load_pixels()
    valid = rng.choice(len(pairs), 8000, replace=False)
    train = ~np.isin(pairs, np.unique(pairs[valid])).any(axis=1)
    images, targets = image_examples(pairs[train], labels[train])
    classes, targets = np.unique(targets, return_inverse=True)
    val_images, val_ids = image_examples(pairs[valid], labels[valid])
    assert not np.intersect1d(images, val_images).size
    probe = rng.choice(len(val_images), 3000, replace=False)
    net = Recognizer(len(classes)).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    log(f"Training on {len(images):,} images with identity labels")
    for epoch in range(args.epochs):
        start = time.monotonic()
        if epoch == max(1, args.epochs * 3 // 4):
            for group in optimizer.param_groups:
                group["lr"] *= .35
        train_epoch(net, optimizer, pixels, images, targets, device, rng, args.batch)
        logits = class_scores(net, pixels, val_images[probe], device, args.batch)
        accuracy = np.mean(classes[logits.argmax(axis=1)] == val_ids[probe])
        log(f"Epoch {epoch + 1}/{args.epochs}: recognition {accuracy:.1%}, {time.monotonic()-start:.1f}s")

    known = (labels >= 0).all(axis=1)
    matrix = fit_matchups(classes, labels[known & train], result[known & train])
    prediction = battle_predictions(net, pixels, pairs[valid], matrix, device, args.batch)
    rmse = np.mean((prediction - result[valid])**2)**.5
    constant = np.mean((result[train].mean() - result[valid])**2)**.5
    log(f"Held-out RMSE {rmse:.5f}; constant {constant:.5f}; competition formula {100*(1-rmse/4.382900214041612):.3f}")

    # Incorporate held-out examples only after recording the validation metric.
    images, ids = image_examples(pairs, labels)
    full_classes, targets = np.unique(ids, return_inverse=True)
    assert np.array_equal(classes, full_classes)
    train_epoch(net, optimizer, pixels, images, targets, device, rng, args.batch)
    matrix = fit_matchups(classes, labels[known], result[known])
    sample["result"] = battle_predictions(net, pixels, test, matrix, device, args.batch)
    assert sample.columns.tolist() == ["row_id", "result"]
    assert sample.row_id.tolist() == [f"test-{i:06d}" for i in range(80000)]
    assert sample.result.between(0, 10).all()
    torch.save({"network": net.cpu().state_dict(), "classes": torch.from_numpy(classes),
                "matchups": torch.from_numpy(matrix)}, ROOT / "cnn.pt")
    sample.to_csv(ROOT / "submission_cnn.csv", index=False)
    log("Saved cnn.pt and 80,000 predictions in submission_cnn.csv")


if __name__ == "__main__":
    main()
