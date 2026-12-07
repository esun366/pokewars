"""The whole pipeline from one config (configs/final.toml): cache the images, train every run the
ensemble needs that does not exist yet, print the local score and write the submission.

The id mapping, source masks, score tables and pseudo labels are shipped inputs (artifacts/);
`pokewars setup ...`, `pokewars matchup`, `pokewars pseudo-pairs` and `pokewars labels` rebuild
them (README.md).
"""

import logging
import tomllib
from pathlib import Path
from typing import Annotated

import typer

from pokewars.data import load_cache, run_dir
from pokewars.predict import ReservationSettings, evaluate, submit
from pokewars.prep import build_cache
from pokewars.train import train_command

log = logging.getLogger(__name__)


def run_command(
    config: Annotated[Path, typer.Argument()] = Path("configs/final.toml"), cache: Path = Path("cache.npz")
) -> None:
    """Train the ensemble's missing runs, then print the local score and write the submission."""
    with open(config, "rb") as f:
        cfg = tomllib.load(f)
    if not cache.exists():
        build_cache(out=cache)
    split_runs, full_runs = [], []
    for member in cfg["member"]:
        recipe, labels = Path(member["recipe"]), Path(member["labels"])
        for full, runs in ((False, split_runs), (True, full_runs)):
            seed = member["full_seed" if full else "split_seed"]
            run = run_dir(recipe, seed, full)
            if not (run / "probs.npz").exists():
                train_command(recipe, seed, full=full, pseudo=labels, cache=cache)
            runs.append(run)
    c, settings = load_cache(cache), ReservationSettings(**cfg["reservation"])
    evaluate(Path(cfg["table_split"]), split_runs, c, settings)
    submit(Path(cfg["table_full"]), split_runs + full_runs, Path(cfg["submission"]), c, settings)
