# Experiment log

Every result below is on the local test unless marked Kaggle: 8,000 labeled training battles held out
(`src/make_split.py`), whose images the classifiers never train on and whose pairs the matchup model
never trains on. Local scores run about 1.7 points above Kaggle (71.38 local scored 69.71 public).

Score = 100 * (1 - RMSE / 4.3829). Benchmarks: Pikachu 65.52, Raichu 81.46, first place 90.54.

## How the data was made

- Every score is exactly `10 * wins / 2048`; even win counts dominate.
- Labeled rows always have `id1 < id2`; no pair repeats across train and test.
- Every test image appears in exactly one test row; no test image appears in training.
- The 1,025 anonymous ids are the real species. Two independent methods mapped them to Pokedex numbers
  (`src/synth.py` and a template matcher; they agree on all 649 ids where both are confident).
- The organizers' own attribution files, deleted from the course repo but readable at commit
  `c71c9a6b`, say the images are 3,172 silhouettes "derived from the original Pokemon artwork collected
  by PokeAPI contributors" by alpha-mask extraction, then augmented by "mirroring, rotation, scaling,
  cropping, bounded occlusion, background shading, blur, contrast changes, noise, and 32x32 grayscale
  output". About 3 sources per species: likely official artwork, HOME renders and front sprites.

## Matchup model (pair of identities -> score), RMSE with true identities

| Model | RMSE |
|---|---|
| per-id strength only (Bradley-Terry) | 3.64 |
| logistic model on real stats and types | 3.13 |
| literal battle simulators (`src/sim_*.py`) | 3.25 at best |
| antisymmetric bilinear, rank 16, MSE | 0.98 |
| same with BCE on score/10 | 0.80 |
| rank 192, lambda 0.3 | 0.74 |
| + real types and stats (`matchup.py --real`) | 0.52 |
| + pairs inferred for unlabeled rows | 0.46 |
| + movesets and abilities, neural (`src/matchup_hc_best.py`, found by hillclimb) | **0.22** |

What drives scores: base-stat total and type advantage in both directions about equally; best attack
stat against the matching defense; speed barely; no first-slot advantage (mean score 5.00).

## Identity classifier (image -> species), per-image accuracy on held-out images

| Change | Effect |
|---|---|
| ResNet, heavy augmentation, 30 epochs | 92.6% |
| 24-view test-time augmentation | +1.1 |
| one-factor sweep at 12 epochs (`sweep_local.log`), base 86.1% | rotation 45: +2.6, width 1.5x: +2.5, light augmentation: +2.1, small zoom: +1.8, no added noise: +1.4, no label smoothing: +1.0 |
| rotation 30 instead of 45 | +0.4 |
| pseudo-labeled images (60k, then 191k, 202k, 206k) | about +1 to +2 |
| 60 epochs instead of 30 | about +1 |
| round-2 recipe (all of the above), one model | **95.6%** |
| distilled student on the ensemble's soft labels | 95.1% |
| end-to-end fine-tune on every row's score | 94.9% |
| ensemble of 7 | **96.0%** |

Did not help: classifiers trained on sprite renders with texture (86-88%), extra sprite sets (back,
showdown, older games), template matching against artwork (hurt), prototype matching (hurt), escnn
(will not install), filename hashing (no leak).

## End to end (local score)

| Pipeline | Local | Kaggle |
|---|---|---|
| team's earlier submission | | 60.85 |
| 60-epoch CNN + real-feature matchup | 68.0 | |
| 3-CNN ensemble | 71.4 | 69.71 |
| 4-CNN ensemble | 71.8 | |
| 7-CNN ensemble + moveset matchup | 74.3 | |
| + cross-row pair reservation (`RESERVE=0.97`) | **77.6** | |

Cross-row pair reservation: each pair occurs once across train and test, so a pair one row claims
with high confidence is forbidden to every other row (`reserve` in `src/pipeline.py`).

## In progress

- classifiers trained with rendered silhouettes of the three PokeAPI sources (`SYNTH=masks.npz`)
- width 2.0, 80 epochs, round-3 pseudo labels
- score-informed joint labels for unlabeled images (Codex suggestion: 97.9% vs 96.6%)
