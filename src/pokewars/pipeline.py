import tomllib
from pathlib import Path
from typing import Annotated

import typer

from pokewars.predict import evaluate_command, submit_command
from pokewars.prep import build_cache
from pokewars.train import train_command


def run_command(
    config: Annotated[Path, typer.Argument()] = Path("configs/final.toml"), cache: Path = Path("cache.npz")
) -> None:
    """Train every run, score the split runs and write the submission."""
    with open(config, "rb") as f:
        cfg = tomllib.load(f)
    if not cache.exists():
        build_cache(out=cache)
    split_runs, full_runs = [], []
    for member in cfg["member"]:
        recipe, labels = Path(member["recipe"]), Path(member["labels"])
        for full, runs in ((False, split_runs), (True, full_runs)):
            seed = member["full_seed" if full else "split_seed"]
            runs.append(train_command(recipe, seed, full=full, pseudo=labels, cache=cache))
    evaluate_command(Path(cfg["table_split"]), split_runs, cache)
    submit_command(Path(cfg["table_full"]), Path(cfg["submission"]), split_runs + full_runs, cache)
