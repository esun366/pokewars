"""Build disposable CPU analysis inputs. Run from the data root with --out SCRATCH."""

import argparse
from pathlib import Path
import struct
import zipfile

import numpy as np
from scipy import ndimage


FEATURES = (
    "area",
    "span",
    "aspect",
    "elongation",
    "cos2",
    "sin2",
    "cx",
    "cy",
    "background",
    "foreground",
    "noise",
    "contrast",
    "fill",
    "edge",
    "texture",
    "sharpness",
    "snr",
    "grad_x",
    "grad_y",
)
MODELS = (
    ("probs_s0_split.npz", 1),
    ("p_small_c45local.npz", 1),
    ("probs_s10_split_c45wsl.npz", 1),
    ("probs_e2e_e2er4.npz", 3),
)


def model_probabilities(path):
    # these archives store P.npy uncompressed, so batches can be read directly from disk
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo("P.npy")
        if member.compress_type != zipfile.ZIP_STORED:
            return np.load(path)["P"]
    with open(path, "rb") as stream:
        stream.seek(member.header_offset + 26)
        name_len, extra_len = struct.unpack("<HH", stream.read(4))
        stream.seek(name_len + extra_len, 1)
        if np.lib.format.read_magic(stream) != (1, 0):
            return np.load(path)["P"]
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        return np.memmap(
            path,
            dtype=dtype,
            mode="r",
            offset=stream.tell(),
            shape=shape,
            order="F" if fortran else "C",
        )


def geometry(mask):
    n, h, w = mask.shape
    y, x = np.ogrid[:h, :w]
    area = np.maximum(mask.sum((1, 2)), 1)

    def mean(v):
        return (mask * v).sum((1, 2)) / area

    cx, cy = mean(x), mean(y)
    vx, vy = mean(x * x) - cx * cx, mean(y * y) - cy * cy
    cov = mean(x * y) - cx * cy

    def span(hist):
        cdf = hist.cumsum(1)
        return 1 + (cdf < 0.98 * area[:, None]).sum(1) - (cdf < 0.02 * area[:, None]).sum(1)

    sx, sy = span(mask.sum(1)), span(mask.sum(2))
    d = np.maximum(vx + vy, 1e-6)
    cos2, sin2 = (vx - vy) / d, 2 * cov / d
    return area, sx, sy, np.hypot(cos2, sin2), cos2, sin2, cx, cy


def measure(raw):
    x = raw.astype(np.float32)
    smooth = ndimage.gaussian_filter(x, (0, 1, 1), mode="nearest", truncate=2)
    fg, bg = np.quantile(smooth, [0.05, 0.85], axis=(1, 2)).astype("f")

    def mean(v, sel):
        return (v * sel).sum((1, 2)) / np.maximum(sel.sum((1, 2)), 1)

    for _ in range(3):
        mask = smooth < ((fg + bg) / 2)[:, None, None]
        fg, bg = mean(smooth, mask), mean(smooth, ~mask)
    area, sx, sy, elong, cos2, sin2, cx, cy = geometry(mask)
    diff = x[:, 1:, 1:] - x[:, :-1, 1:] - x[:, 1:, :-1] + x[:, :-1, :-1]
    noise = np.median(abs(diff), axis=(1, 2)) / 1.34898
    contrast = np.maximum(bg - fg, 1)
    around = ndimage.uniform_filter(mask.astype("f"), (1, 5, 5), mode="nearest")
    inside = around > 0.98
    texture = np.sqrt(mean((smooth - fg[:, None, None]) ** 2, inside)) / contrast
    grad = np.hypot(np.gradient(smooth, axis=1), np.gradient(smooth, axis=2))
    sharp = mean(grad, (around > 0.2) & (around < 0.8)) / contrast
    edge = (
        mask[:, 0].sum(1) + mask[:, -1].sum(1) + mask[:, :, 0].sum(1) + mask[:, :, -1].sum(1)
    ) / 128
    y, xx = np.ogrid[:32, :32]

    def slope(coord):
        return mean(smooth, (around < 0.02) & (coord > 20)) - mean(
            smooth, (around < 0.02) & (coord < 11)
        )

    return np.column_stack(
        (
            area / 1024,
            np.maximum(sx, sy),
            np.log(sy / sx),
            elong,
            cos2,
            sin2,
            cx,
            cy,
            bg,
            fg,
            noise,
            contrast,
            area / (sx * sy),
            edge,
            texture,
            sharp,
            contrast / (noise + 1),
            slope(xx),
            slope(y),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["features", "probs"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.part == "features":
        imgs = np.load("cache.npz")["imgs"]
        result = np.concatenate([measure(imgs[i : i + 512]) for i in range(0, len(imgs), 512)])
        assert np.isfinite(result).all()
        np.savez(args.out / "features.npz", x=result.astype("f"), names=FEATURES)
        print("features", result.shape)
    else:
        models = [(model_probabilities(path), weight) for path, weight in MODELS]
        n = len(models[0][0])
        top = np.empty((n, 20), np.int16)
        val = np.empty((n, 20), np.float32)
        for start in range(0, n, 1024):
            sl = slice(start, start + 1024)
            p = sum(m[sl].astype("f") * w for m, w in models)
            p[:, 0] = -1
            cand = np.argpartition(p, -20, axis=1)[:, -20:]
            order = np.argsort(-np.take_along_axis(p, cand, 1), axis=1)
            top[sl] = np.take_along_axis(cand, order, 1)
            val[sl] = np.take_along_axis(p, top[sl], 1) / sum(w for _, w in models)
        np.savez(args.out / "probs.npz", ids=top, p=val)
        print("probabilities", top.shape)


if __name__ == "__main__":
    main()
