"""Golden outputs: proof that a refactor leaves training and prediction outputs unchanged.

`python tests/golden.py record DIR` saves outputs of the current code; `python tests/golden.py
check DIR` recomputes them and requires exact equality (sha256 for the submission CSV,
np.array_equal for arrays). Runs on CPU with deterministic algorithms. Needs the course data cache
and the v16 probs, so it is not part of the pytest suite:

  POKEWARS_GOLDEN_CACHE   cache.npz of the full data
  POKEWARS_GOLDEN_RUNS    folder with v16 run dirs lvd, cnx (split) and lvdfull, cnxfull (full)
  POKEWARS_GOLDEN_CSV     folder with the PokeAPI csvs (for the matchup features)
"""

import hashlib
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ["POKEWARS_GOLDEN_CACHE"])
RUNS = Path(os.environ["POKEWARS_GOLDEN_RUNS"])
os.environ.setdefault("POKEWARS_EXT", os.environ["POKEWARS_GOLDEN_CSV"])
os.environ.setdefault("POKEWARS_DATA", str(REPO / "data"))
os.chdir(REPO)  # artifacts/ and data/ are relative to the repo root

from pokewars import data, matchup, net, predict, render, train  # noqa: E402

print("pokewars from", Path(data.__file__).parent, flush=True)

torch.use_deterministic_algorithms(True)
torch.set_num_threads(4)


def prediction(out: dict) -> None:
    """per-row soft-reservation predictions, the submission csv, pseudo pairs and labels"""
    cache = data.load_cache(CACHE)
    split, full = [RUNS / "lvd", RUNS / "cnx"], [RUNS / "lvdfull", RUNS / "cnxfull"]
    settings = [predict.ReservationSettings()] if hasattr(predict, "ReservationSettings") else []  # c2d9d8a
    local = predict.reserve_rows(split, REPO / "artifacts/table_split.npy", cache, True, *settings)
    out["local_pred"], out["local_pair"] = local.pred, local.pair
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "submission.csv"
        predict.submit_command(REPO / "artifacts/table_full.npy", csv, split + full, cache=CACHE)
        out["submission_sha256"] = np.array(hashlib.sha256(csv.read_bytes()).hexdigest())
        predict.pseudo_pairs_command(
            REPO / "artifacts/table_split.npy", Path(tmp) / "pairs.npz", split, cache=CACHE
        )
        for k, v in np.load(Path(tmp) / "pairs.npz").items():
            out[f"pairs_{k}"] = v
        predict.labels_command(
            REPO / "artifacts/table_full.npy", Path(tmp) / "labels.npz", split + full, cache=CACHE
        )
        for k, v in np.load(Path(tmp) / "labels.npz").items():
            out[f"labels_{k}"] = v


def small_cache(path: Path) -> None:
    """the first 3,000 training rows and their images, no test rows"""
    c = data.load_cache(CACHE)
    rows = np.arange(3000)
    used = np.unique(np.concatenate([c["tr1"][rows], c["tr2"][rows]]))
    index = np.full(len(c["imgs"]), -1)
    index[used] = np.arange(len(used))
    none = np.zeros(0, int)
    pairs = dict(tr1=index[c["tr1"][rows]], tr2=index[c["tr2"][rows]], te1=none, te2=none)
    np.savez(path, imgs=c["imgs"][used], id1=c["id1"][rows], id2=c["id2"][rows], y=c["y"][rows], **pairs)


def training(out: dict) -> None:
    """weights and probs of a 2-epoch run of each recipe, shrunk, on a small cache"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        small_cache(tmp / "cache.npz")
        (tmp / "artifacts").symlink_to(REPO / "artifacts")
        for name in ("level_resnet", "convnext"):
            text = (REPO / "configs" / f"{name}.toml").read_text()
            text = text.replace("width = 2.0", "width = 0.25").replace("width = 1.5", "width = 0.25")
            text = text.replace("epochs = 80", "epochs = 2").replace("epochs = 40", "epochs = 2")
            if "label_smoothing" not in train.Recipe.__dataclass_fields__:  # dropped after c2d9d8a; it was 0
                text = text.replace("label_smoothing = 0.0\n", "")
            elif "label_smoothing" not in text:
                text += "\nlabel_smoothing = 0.0"
            (tmp / f"{name}.toml").write_text(text + "\n")
            os.chdir(tmp)
            run = train.train_command(tmp / f"{name}.toml", 7, full=True, cache=tmp / "cache.npz")
            os.chdir(REPO)
            for k, v in torch.load(tmp / run / "model.pt").items():
                out[f"{name}_weight_{k}"] = v.numpy()
            out[f"{name}_probs"] = np.load(tmp / run / "probs.npz")["P"]


def views_and_renders(out: dict) -> None:
    masks, _ = render.load_masks(REPO / "artifacts/source_masks.npz", "cpu")
    weights = torch.tensor(np.load(REPO / "artifacts/source_mask_weights.npy"))
    torch.manual_seed(0)
    img, rows = render.render_levels(masks, 64, weights)
    out["render_img"], out["render_rows"] = img.numpy(), rows.numpy()
    x = net.normalize(torch.tensor(data.load_cache(CACHE)["imgs"][:16])[:, None])
    out["views"] = torch.stack(net.tta_views(x)).numpy()
    torch.manual_seed(0)
    out["augment"] = net.augment(x, 30.0, 0.08).numpy()


def matchup_fit(out: dict) -> None:
    """a 1-seed, 2-epoch, narrow refit of the split table"""
    c = data.load_cache(CACHE)
    lab = np.where(c["id1"] >= 0)[0]
    keep = ~np.isin(lab, np.load(REPO / "artifacts/split.npz")["test_rows"])
    pairs = dict(a=c["id1"][lab][keep], b=c["id2"][lab][keep], y=c["y"][lab][keep])
    features = matchup.build_features(matchup.dex_of_anon(REPO / "artifacts/mapping.npz"))
    out["id_features"], out["pair_features"] = features
    cfg = matchup.MatchupConfig(seeds=1, epochs=2, hidden=64)
    pseudo = dict(np.load(REPO / "artifacts/pseudo_pairs_split.npz"))
    out["table"] = matchup.fit_table(*features, pairs, pseudo, cfg)


def compute() -> dict:
    out = {}
    for part in (views_and_renders, matchup_fit, training, prediction):
        part(out)
        print("computed", part.__name__, flush=True)
    return out


if __name__ == "__main__":
    mode, folder = sys.argv[1], Path(sys.argv[2])
    out = compute()
    if mode == "record":
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "golden.npz", **out)
        print("recorded", len(out), "arrays")
    else:
        golden = np.load(folder / "golden.npz")
        bad = [k for k in golden.files if k not in out or not np.array_equal(golden[k], out[k])]
        bad += [k for k in out if k not in golden.files]
        print("golden check:", "PASS" if not bad else f"FAIL {bad}", f"({len(golden.files)} arrays)")
        sys.exit(1 if bad else 0)
