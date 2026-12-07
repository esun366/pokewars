# Pokewars: code of the final submission

Team LavaPoke, CS 3780/5780 Pokewars. This is the code that trained the models and wrote the final
submission (Kaggle public score 84.82). The task: from two noisy 32x32 Pokemon silhouettes, predict
the battle score (0 to 10).

## Method

1. **Identify each Pokemon.** Classifiers over the 1,025 anonymous ids (about 98% right per image),
   trained on the labeled images, pseudo labels for the unlabeled and test images, and synthetic
   silhouettes rendered from PokeAPI artwork. The renderer copies the real images' three difficulty
   levels, where rotation, blur, contrast and occlusion all get harder together.
2. **Predict each pair's score.** A matchup model built on PokeAPI stats, types, movesets and
   abilities gives a score table for every pair of species (error 0.19 out of 10 with true ids).
3. **Combine them under the dataset's rules.** Each pair of species occurs once across train and
   test, and the first id is always smaller. Soft pair reservation multiplies each row's weight on
   a pair by the chance that no other row owns it, for 3 rounds; each battle's prediction is the
   average score over its likely pairs.

The final ensemble is 5 model pairs from 2 recipes: one ResNet and four ConvNeXt (different seeds).
Each pair is a run trained without the 8,000 local-test battles (to measure it) and a run trained on
all labeled data; the submission averages all 10.

## Files

| File | What it does |
|---|---|
| `src/pokewars/prep.py` | read the competition files, cache the images, make the local test split |
| `src/pokewars/mapping.py`, `masks.py` | one-time setup: anonymous id -> Pokedex number, source silhouettes |
| `src/pokewars/render.py` | synthetic training images at the three difficulty levels |
| `src/pokewars/net.py` | the ResNet and ConvNeXt, augmentation, the 16 test-time views |
| `src/pokewars/train.py` | train one run from a recipe; writes its predictions for every image |
| `src/pokewars/matchup.py` | the matchup model and its score table |
| `src/pokewars/soft_reserve.py` | soft pair reservation |
| `src/pokewars/predict.py` | local score, pseudo labels, pseudo pairs, the Kaggle file |
| `src/pokewars/pipeline.py`, `cli.py` | the `pokewars` command; `pokewars run` runs the final stages (cache, train every run, local score, submission) from the precomputed inputs named by the config |
| `src/pokewars/data.py` | shared paths and helpers |
| `configs/level_resnet.toml`, `convnext.toml` | the two training recipes |
| `configs/final.toml` | the submitted ensemble: recipes, seeds, labels, score tables |
| `pyproject.toml` | dependencies and the `pokewars` command |

Every module opens with a docstring describing its role.

## Running

`pip install -e .` (Python 3.12, a CUDA GPU for training), then from this folder:

    pokewars run configs/final.toml

It needs the course data in `data/` and these precomputed inputs in `artifacts/`:

- `split.npz` (local test split)
- `mapping.npz` (id mapping)
- `trust.npz` (trust set)
- `source_masks.npz` and its weights `source_mask_weights.npy` (source masks)
- `table_split.npy`, `table_full.npy` (score tables)
- `pseudo_labels_r9.npz` (pseudo labels)

Those inputs are not part of this upload: they are data, produced once by earlier versions of this
code. Pseudo pairs are an intermediate used only to rebuild the score tables. Rebuilding the score
tables, id mapping and source masks also needs the PokeAPI tables and sprites in `ext/`, and
rebuilding the trust set and source masks needs `artifacts/mapping_templates.npz` and
`artifacts/form_urls.tsv`.

## External data

Only PokeAPI's public GitHub repositories, no pretrained models: sprites (official artwork and HOME
renders, including alternate forms) for the id mapping and the synthetic silhouettes, and data tables
(stats, types, moves, learnsets, abilities) for the matchup model.
