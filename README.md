# Pokéwars

Predicts battle scores for CS 3780/5780 Pokéwars. Each row holds two noisy 32x32 silhouettes of
anonymous Pokemon, and its score is the first one's win rate (0 to 10). The approach has three
parts: classifiers name the anonymous identity in each image, a matchup model predicts the score
of every pair of identities, and soft pair reservation combines both over all rows at once.
Final submission: v18, 1 ResNet pair + 4 ConvNeXt pairs trained with this code, local 86.59,
Kaggle 84.82 (MODELS.md, EXPERIMENTS.md). SUBMISSIONS.md logs every Kaggle submission, and
KEY_INSIGHTS.md summarizes the method.

This repo is a cleaned version of the code that produced the submissions. The original scripts
are in git history (commit `f125a2a`, flat `src/`). "Changes from the original code" below lists
every change of behaviour.

## Pipeline at a glance

One-time setup, shipped in `artifacts/` (`pokewars setup ...`; a reader can skip it):

- `split`: hold out 8,000 labeled rows and their images as a local test set that mimics Kaggle.
- `map-ids`, `trust`: map the 1,025 anonymous ids to real Pokedex numbers. This unlocks real
  types, stats and movesets for the matchup model, and labels for synthetic images.
- `masks`: the organizers' source silhouettes (PokeAPI artwork, HOME renders, alternate forms).

The pipeline (`pokewars run configs/final.toml` does steps 1, 2 and 6):

1. `cache`: decode every image once into one array.
2. `train`: identity classifiers trained on real, pseudo-labeled and synthetic images. The
   synthetic images come from a renderer that copies the real generator's difficulty levels
   (97.4% held-out top-1 for one ResNet, 98.1% for the ConvNeXt), and predictions average 16
   near-identity test-time views (+1.2 local score).
3. `matchup`: a neural antisymmetric model on types, stats, movesets and abilities gives the
   score table T[a, b]. Its RMSE with true ids is 0.19 (0.22 with older pseudo pairs), against
   3.6 for per-id strength.
4. `pseudo-pairs`: the most likely pair of each unlabeled training row, as extra matchup
   training data (RMSE 0.52 -> 0.46 in the earlier model).
5. `labels`: pseudo labels for test and unlabeled images from their rows' pair posteriors, for
   the next round of training.
6. `evaluate`, `submit`: each row's expected score under its pair posterior. Pairs follow the
   dataset's rules (first id < second, no pair seen in training), and rows compete for pairs
   because each pair occurs once (soft reservation: local 74.3 -> 77.6 for hard reservation,
   +0.3 more for soft). Steps 4 and 5 use the same soft reservation.

## Layout

```
src/pokewars/         the pipeline package; `pokewars <step>` runs each step (cli.py)
  pipeline.py         `pokewars run`: the whole build from configs/final.toml
  data.py             file locations, cache, labeled images, seen pairs, run outputs
  prep.py             image cache and local test split
  mapping.py          setup: anonymous id -> Pokedex number, trusted species
  masks.py            setup: source silhouettes and per-mask render weights
  render.py           the level renderer for synthetic training images
  net.py              ResNet and ConvNeXt, augmentation, near16 test-time views
  train.py            classifier training from a recipe
  matchup.py          matchup features, model and table fit
  soft_reserve.py     soft pair reservation
  predict.py          evaluate, labels, pseudo pairs, submit
configs/              final.toml (the ensemble) and the training recipes
artifacts/            shipped inputs (see Artifacts)
runs/                 training outputs: runs/<recipe>/<seed>-<split|full>/{model.pt,probs.npz,config.toml}
tests/                fast cpu tests of the core pieces
experiments/          one-off analysis scripts and notes, kept as evidence (experiments/README.md)
hc/                   the hillclimb problem that found the matchup model
EXPERIMENTS.md        every result, with local and Kaggle scores
MODELS.md             the submitted ensemble: members, recipes, seeds, build command
SUBMISSIONS.md        every Kaggle submission and its score
KEY_INSIGHTS.md       the method and what mattered most, self-contained
FAQ.md                short answers to the questions asked about the submission
FORM_ANSWERS.md       answers for the course supplement form, and what each teammate submits
SUBMISSION.md         the README of the code zip uploaded with the form
```

## How to run

Prerequisites: Python 3.12 through [uv](https://docs.astral.sh/uv/) (it installs the
dependencies in `pyproject.toml` on first use), a CUDA GPU for training, and the course data in
`data/` (train.csv, test.csv, sample_submission.csv and the images). Regenerating artifacts also
needs the PokeAPI files in `ext/`. Run every command from the repo root: `uv run pokewars <step>`,
or `./run.sh pokewars <step>` on NixOS, which needs nix with flakes and puts the libraries the pip
wheels need on the loader path. `POKEWARS_DATA` and `POKEWARS_EXT` override the two folders.

```sh
uv run pokewars run configs/final.toml     # train the 10 runs (hours each), local score, submission.csv
uv run pokewars --help                     # the single steps
uv run pokewars train --help               # one step's arguments
uv run pytest -q                           # tests
```

Seeds are fixed, but training enables the cuDNN autotuner, so a rerun is close to, not bit-for-bit
equal to, an earlier run. `train` refuses an existing run directory; its config.toml records the
recipe, seed and pseudo labels the run used. `run` trains every run afresh, so if it stops partway,
train the missing runs and finish with the evaluate and submit commands below. `tests/golden.py`
records and checks exact outputs on CPU (a small training run per recipe, renders, views, a matchup
fit, the submission), to prove a refactor changes nothing; its docstring lists the inputs it needs.

Single steps, for partial runs:

```sh
uv run pokewars train configs/convnext.toml 331 --pseudo artifacts/pseudo_labels_r9.npz         # runs/convnext/331-split
uv run pokewars train configs/convnext.toml 332 --full --pseudo artifacts/pseudo_labels_r9.npz  # runs/convnext/332-full
uv run pokewars evaluate artifacts/table_split.npy \
  runs/level_resnet/321-split runs/convnext/331-split
uv run pokewars submit artifacts/table_full.npy submission.csv \
  runs/level_resnet/321-split runs/convnext/331-split runs/level_resnet/322-full runs/convnext/332-full
uv run pokewars labels artifacts/table_full.npy pseudo_labels_next.npz \
  runs/level_resnet/321-split runs/convnext/331-split runs/level_resnet/322-full runs/convnext/332-full
uv run pokewars pseudo-pairs artifacts/table_split.npy pairs_split.npz \
  runs/level_resnet/321-split runs/convnext/331-split
uv run pokewars matchup split artifacts/table_split_next.npy --pseudo-pairs pairs_split.npz
```

## External data

- Course data (`data/`): the competition's train.csv, test.csv, sample_submission.csv, images.
- PokeAPI CSVs (`ext/`, from github.com/PokeAPI/pokeapi `data/v2/csv`): pokemon.csv,
  pokemon_types.csv, pokemon_stats.csv, type_efficacy.csv, moves.csv, pokemon_moves.csv,
  pokemon_abilities.csv.
- PokeAPI sprites (from github.com/PokeAPI/sprites, `sprites/pokemon/`), as `<dex>.png`:
  `ext/art/` (other/official-artwork), `ext/v_home/` (other/home), `ext/sprites/` (front
  sprites, used by `setup map-ids` only). `setup masks` downloads the forms itself from
  artifacts/form_urls.tsv: HOME female files and the official-artwork and HOME files of PokeAPI
  ids above 10000 (megas, gmax, regional and other forms).

## Artifacts

`artifacts/` holds inputs that earlier models produced; the pipeline reads them by default. Some
cannot be regenerated bit for bit, as their producers no longer exist; split.npz is
deterministic and `setup trust` reproduces trust.npz exactly.

| File | What | Produced by |
|---|---|---|
| split.npz | local test rows and held-out images | `pokewars setup split` (deterministic, seed 42) |
| mapping.npz | anonymous id -> Pokedex number | `pokewars setup map-ids` |
| mapping_templates.npz | the template matcher's independent mapping | experiments/map2_match.py |
| trust.npz | Pokedex numbers trusted for rendering (1,020) | `pokewars setup trust` (reproduces it exactly) |
| form_urls.tsv | the alternate-form and female pngs to download | the PokeAPI sprites repo listing |
| source_masks.npz | 2,785 source silhouettes | `pokewars setup masks` |
| source_mask_weights.npy | equal render share per species | `pokewars setup masks` |
| table_split.npy | score table without the local test rows | `pokewars matchup split` with pseudo_pairs_split.npz |
| table_full.npy | score table on all labeled rows | `pokewars matchup full` with pseudo_pairs_full.npz |
| pseudo_pairs_split.npz, pseudo_pairs_full.npz | pairs of the unlabeled rows | `pokewars pseudo-pairs` with two earlier ResNets' probs (MODELS.md) |
| pseudo_labels_r9.npz | round 9 pseudo labels | `pokewars labels` on the ensembles of their time |

Built by `pokewars run`: cache.npz (only if missing), runs/, the submission. The tables and the
pseudo labels depend on earlier ensembles (through pseudo pairs and labels): to rebuild them from
scratch, fit
the tables without `--pseudo-pairs`, train without `--pseudo`, then alternate `labels` and
`train`, and `pseudo-pairs` and `matchup`.

## Changes from the original code

Organizational changes keep behaviour; checked against commit `f125a2a`: identical outputs for
the network forward pass, training augmentation, soft reservation and the matchup features; the
v16 probs reproduce local 86.26, and the saved checkpoints reproduce held-out top-1 98.11
(ConvNeXt) and 97.64 (ResNet) through the cleaned near16 views. These changes alter numbers:

- The test-time turns and blur and the renderer's blur use kornia (largest pixel difference of
  a turn 1.2e-5; the blurs are equal); the renderer draws its random numbers in another order.
- Training predicts with near16 views directly (the original predicted with other view sets and
  re-predicted later).
- An ensemble is the equal-weight mean of its runs (the submissions used weight 1 for every
  member already).
- Pseudo pairs for the matchup model come from soft reservation, the same posterior the
  submission uses, instead of a separate per-row pair posterior.
- The level renderer, ResNet, ConvNeXt, recipes, soft reservation and matchup model are
  otherwise unchanged. The older renderers, recipes and options (photometric augmentation,
  distillation, end-to-end fine-tuning, re-predicting saved models) are in experiments/legacy/
  and git history.

## Findings that shape the design

- Every labeled row has `pokemon_id1 < pokemon_id2`, and no pair repeats, so test pairs are new
  pairs that also satisfy `id1 < id2`.
- Every score is exactly `10 * wins / 2048`: the win rate of simulated battles.
- A per-id strength model is useless (RMSE 3.6). An antisymmetric bilinear logit fit with
  binary cross-entropy on `score / 10` gets RMSE 0.80 with true identities.
- 1,025 identities are the real Pokemon species, so real types and stats can be used once ids
  are mapped to Pokedex numbers (allowed per the course Ed answer, if described in the form).

`hc/` holds the [hillclimb](https://github.com/rebase-energy/hillclimb) problem that searched
for a better matchup model against hidden pairs; `matchup.py` is its best solution.
