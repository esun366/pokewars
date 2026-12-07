"""Shared data helpers: file locations, the image cache, labeled images, seen pairs, run outputs.

Every stage reads the same cache.npz (from `pokewars cache`) and the same training runs (from
`pokewars train`), so their loaders live here once.

A run directory runs/<recipe>/<seed>-<split|full>/ holds model.pt, config.toml and probs.npz,
whose `P` is (n_images, 1026) class probabilities for every cached image, column 0 unused because
anonymous ids run 1..1025. An ensemble is a list of run directories.
"""

import os
from pathlib import Path

import numpy as np
import torch

N_SPECIES = 1025  # anonymous ids and Pokedex numbers both run 1..N_SPECIES
N_IDS = N_SPECIES + 1  # size of arrays indexed by id; index 0 unused
GRAY = 255  # gray levels per unit intensity
RMSE_SCALE = 4.382900214041612  # kaggle score = 100 * (1 - rmse / RMSE_SCALE)
DATA_DIR = Path(os.environ.get("POKEWARS_DATA", "data"))  # course data: train.csv, test.csv, images
EXT_DIR = Path(os.environ.get("POKEWARS_EXT", "ext"))  # PokeAPI csvs and sprites (see README.md)
# shipped inputs, regenerated in place by the step named beside each (README.md, "Artifacts")
ARTIFACTS = Path("artifacts")
SPLIT = ARTIFACTS / "split.npz"  # pokewars setup split
MAPPING = ARTIFACTS / "mapping.npz"  # pokewars setup map-ids
MAPPING_TEMPLATES = ARTIFACTS / "mapping_templates.npz"  # experiments/map2_match.py
TRUST = ARTIFACTS / "trust.npz"  # pokewars setup trust
MASKS = ARTIFACTS / "source_masks.npz"  # pokewars setup masks
MASK_WEIGHTS = ARTIFACTS / "source_mask_weights.npy"  # pokewars setup masks
RUNS = Path("runs")


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_cache(path: Path | str = "cache.npz") -> dict[str, np.ndarray]:
    """imgs (n, 32, 32) uint8; tr1, tr2, te1, te2: image index per row; id1, id2 (-1 = unlabeled); y"""
    with np.load(path) as z:
        return dict(z)


def labeled_images(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """unique (image index, id) of every image in a labeled training row"""
    img = np.concatenate([cache["tr1"], cache["tr2"]])
    ids = np.concatenate([cache["id1"], cache["id2"]])
    known = ids >= 0
    lab_img, lab_id = np.unique(np.stack([img[known], ids[known]], 1), axis=0).T
    return lab_img, lab_id


def seen_mask(cache: dict, device: str) -> torch.Tensor:
    """(N_IDS, N_IDS) bool, true for the ordered pairs of labeled training rows; a pair occurs once
    across train and test, so test rows can never hold these pairs"""
    lab = cache["id1"] >= 0
    seen = torch.zeros(N_IDS, N_IDS, dtype=torch.bool, device=device)
    seen[cache["id1"][lab], cache["id2"][lab]] = True
    return seen


def run_dir(recipe: Path, seed: int, full: bool) -> Path:
    """where a training run keeps model.pt, probs.npz and config.toml"""
    return RUNS / Path(recipe).stem / f"{seed}-{'full' if full else 'split'}"


def load_probs(runs: list[Path], sharp: float = 2.0) -> np.ndarray:
    """equal-weight mean of the runs' probs (equal weights beat hand-tuned ones by 0.3), raised to
    `sharp` and renormalised per image (power 2 was best on the local test, fableB_notes.md)"""
    total = sum(np.load(Path(run) / "probs.npz")["P"].astype(np.float32) for run in runs) / len(runs)
    total = total**sharp
    return total / total.sum(1, keepdims=True)


def valrows_path(table: Path | str) -> Path:
    """the labeled-row indices held out of a split table fit, saved next to it"""
    table = Path(table)
    return table.with_name(table.stem + "_valrows.npy")


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(((np.clip(pred, 0, 10) - y) ** 2).mean()))


def kaggle_score(rmse_value: float) -> float:
    return 100 * (1 - rmse_value / RMSE_SCALE)
