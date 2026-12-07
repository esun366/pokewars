"""The `pokewars` command: `run` builds the submission from configs/final.toml; the other commands
run single steps. `setup` rebuilds only the local test split, the id mapping, the trust set and the
source masks in artifacts/; score tables, pseudo pairs and pseudo labels have their own commands."""

import logging

import typer

from pokewars import mapping, masks, matchup, pipeline, predict, prep, train

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
setup = typer.Typer(
    no_args_is_help=True,
    help="One-time setup: rebuild the local test split, id mapping, trust set and source masks (artifacts/).",
)
app.add_typer(setup, name="setup")


@app.callback()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")


app.command("run")(pipeline.run_command)
app.command("cache")(prep.build_cache)
app.command("train")(train.train_command)
app.command("matchup")(matchup.matchup_command)
app.command("pseudo-pairs")(predict.pseudo_pairs_command)
app.command("labels")(predict.labels_command)
app.command("evaluate")(predict.evaluate_command)
app.command("submit")(predict.submit_command)
setup.command("split")(prep.make_split)
setup.command("map-ids")(mapping.map_ids_command)
setup.command("trust")(mapping.trust_command)
setup.command("masks")(masks.masks_command)
