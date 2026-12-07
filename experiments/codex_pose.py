"""Test relative pose between partners, with independent and shared-render controls."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path("src").resolve()))
import sprites

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codex_cache import FEATURES, measure
from codex_signals import features_by_id


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sprites.dev = "cpu"
    torch.set_num_threads(2)
    rng = np.random.default_rng(474)
    cols = [FEATURES.index(n) for n in ("area", "span", "cos2", "sin2")]
    c = np.load("cache.npz")
    f = np.load(args.out / "features.npz")["x"][:, cols]
    f[:, :2] = np.log(f[:, :2])
    label = np.zeros(len(f), int)
    lab = c["id1"] > 0
    for s in ("1", "2"):
        label[c["tr" + s][lab]] = c["id" + s][lab]
    tr = np.setdiff1d(np.flatnonzero(label), np.load("split.npz")["hold_img"])
    mu = features_by_id(f[tr], label[tr])

    def pose(x, y):
        ref = np.sign(mu[y, 2])
        angle = 0.5 * np.arctan2(x[:, 3] * ref, x[:, 2] * ref)
        stable = (np.abs(mu[y, 2]) > 0.04) & (np.hypot(x[:, 2], x[:, 3]) > 0.15)
        return x[:, 0] - mu[y, 0], x[:, 1] - mu[y, 1], angle, stable

    def show(name, first, second):
        a, b, t, s = first
        c, d, u, v = second
        sel = s & v
        cor = lambda x, y: np.corrcoef(x, y)[0, 1]
        print(
            name,
            "all, stable, species-relative area/span/rotation/absolute rotation r",
            len(a),
            sel.sum(),
            np.round([cor(a, c), cor(b, d), cor(t[sel], u[sel]), cor(abs(t[sel]), abs(u[sel]))], 4),
            flush=True,
        )

    a, b = c["tr1"][lab], c["tr2"][lab]
    show("labeled rows", pose(f[a], label[a]), pose(f[b], label[b]))
    z = np.load(args.out / "probs.npz")
    ids, p = z["ids"][:, 0], z["p"][:, 0]
    a, b = c["te1"], c["te2"]
    ok = (p[a] > 0.9) & (p[b] > 0.9)
    a, b = a[ok], b[ok]
    show("confident test rows", pose(f[a], ids[a]), pose(f[b], ids[b]))
    mp = np.load("mapping.npz")
    inv = np.zeros(1026, int)
    inv[mp["dex"]] = mp["anon"]
    mz = np.load("masks.npz")
    masks = torch.from_numpy(mz["mask"][:, None].astype("f") / 255)
    perm = rng.permutation(len(masks))
    maskbanks = (masks, masks[perm])
    labels = (inv[mz["dex0"] + 1], inv[mz["dex0"][perm] + 1])
    factors = [[], []]
    for step in range(32):
        for side in range(2):
            # identical draws of nuisance parameters applied to distinct source masks
            torch.manual_seed(8317 + step)
            x, j = sprites.render_silhouettes(maskbanks[side], 256)
            a = measure((x[:, 0].numpy() * 255).round().astype("B"))[:, cols]
            a[:, :2] = np.log(a[:, :2])
            factors[side].append(pose(a, labels[side][j.numpy()]))
    first, second = [[np.concatenate(v) for v in zip(*side)] for side in factors]
    show("shared augmentations, renders", first, second)
    p = rng.permutation(len(first[0]))
    show("shuffled renders", first, [v[p] for v in second])


if __name__ == "__main__":
    main()
