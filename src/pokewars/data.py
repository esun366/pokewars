import os
from pathlib import Path

import numpy as np
import torch

N_SPECIES = 1025
N_IDS = N_SPECIES + 1  # ids start at 1, so index 0 is unused
GRAY = 255
RMSE_SCALE = 4.382900214041612
DATA_DIR = Path(os.environ.get("POKEWARS_DATA", "data"))
EXT_DIR = Path(os.environ.get("POKEWARS_EXT", "ext"))
ARTIFACTS = Path("artifacts")
SPLIT = ARTIFACTS / "split.npz"
MAPPING = ARTIFACTS / "mapping.npz"
MAPPING_TEMPLATES = ARTIFACTS / "mapping_templates.npz"
TRUST = ARTIFACTS / "trust.npz"
MASKS = ARTIFACTS / "source_masks.npz"
MASK_WEIGHTS = ARTIFACTS / "source_mask_weights.npy"
RUNS = Path("runs")


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# id1 and id2 are -1 in unlabeled rows
def load_cache(path: Path | str = "cache.npz") -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return dict(z)


def labeled_images(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    img = np.concatenate([cache["tr1"], cache["tr2"]])
    ids = np.concatenate([cache["id1"], cache["id2"]])
    known = ids >= 0
    lab_img, lab_id = np.unique(np.stack([img[known], ids[known]], 1), axis=0).T
    return lab_img, lab_id


def seen_mask(cache: dict, device: str) -> torch.Tensor:
    lab = cache["id1"] >= 0
    seen = torch.zeros(N_IDS, N_IDS, dtype=torch.bool, device=device)
    seen[cache["id1"][lab], cache["id2"][lab]] = True
    return seen


def run_dir(recipe: Path, seed: int, full: bool) -> Path:
    return RUNS / Path(recipe).stem / f"{seed}-{'full' if full else 'split'}"


def load_probs(runs: list[Path], sharp: float = 2.0) -> np.ndarray:
    total = sum(np.load(Path(run) / "probs.npz")["P"].astype(np.float32) for run in runs) / len(runs)
    total = total**sharp
    return total / total.sum(1, keepdims=True)


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(((np.clip(pred, 0, 10) - y) ** 2).mean()))


def kaggle_score(rmse_value: float) -> float:
    return 100 * (1 - rmse_value / RMSE_SCALE)
