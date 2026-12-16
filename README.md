# Pokewars

Team LavaPoke's final submission for CS 3780/5780 (Kaggle public score 84.82). It predicts a battle
score from two noisy Pokemon silhouettes.

The only external data is PokeAPI's public artwork and data tables. No pretrained models are used.

## Run

You need Python 3.12 and a CUDA GPU. Put the course data in `data/`.

    pip install -e .
    pokewars run configs/final.toml

This trains the models and writes `submission.csv`. `pokewars --help` lists the single steps.

## When it breaks

- A file in `artifacts/` is missing: get it from the team's repo.
- `runs/... exists`: delete that folder or use another seed.
- `run` stopped partway: train each missing run with `pokewars train --pseudo <labels>`, and add
  `--full` for a `full_seed`. Then run `pokewars submit`.
- A file in `ext/` is missing: get it from the PokeAPI `pokeapi` and `sprites` repos on GitHub.
- `pokewars` can't load a library on NixOS: use `./run.sh pokewars` from the repo.
