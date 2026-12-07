# Experiment log

Every result below is on the local test unless marked Kaggle: 8,000 labeled training battles held out
(`pokewars setup split`), whose images the classifiers never train on and whose pairs the matchup
model never trains on. Local scores run 1.45 to 2.9 points above Kaggle ("Local score vs Kaggle"
below).

Score = 100 * (1 - RMSE / 4.3829). Benchmarks: Pikachu 65.52, Raichu 81.46, first place 90.54.

Script paths (`src/...`) refer to the flat layout of commit `f125a2a`; experiments/README.md says
where each script went.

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
| + cross-row pair reservation (`RESERVE=0.97`) | 77.6 | |
| v4: + 2x-wide 80-epoch and synthetic-silhouette models | 78.3 | |
| + round-4 and end-to-end models (ensemble saturates) | 78.4 | |
| + deeper network (3 blocks per stage) on round-5 labels | 79.1 | |
| + unlabeled-row pairs re-inferred with the current ensemble | 79.4 | |
| v7: + big synthetic/round-4 model, soft reservation (`src/fable5_soft.py`) | 79.6 | |
| v8: equal weights for every model (hand-tuned weights lost 0.3) | 79.8 | |
| v9: + round-6 wide and deep 80-epoch models | 80.0 | |
| v10: + fitted-renderer models and a local round-6 model | 80.15 | 78.70 |
| v11: fresh ensemble, level-renderer pair (97.4% single model) + 7 local models, near16 views | 81.84 | |
| v12: + second level-renderer pair, more near16 local models | 82.68 | |
| v13: + third level-renderer pair (97.6%, per-level occlusion), 11 split members | 83.13 | 81.37 |
| v13c: v13 without the 6 legacy members (5 split members) | 84.26 | 82.02 |
| v14s: 3 level-renderer ResNet pairs + 1 ConvNeXt pair (8 models, 2 recipes) | 86.39 | 83.47 |
| v16: 1 level-renderer ResNet pair + 1 ConvNeXt pair (4 models) | 86.26 | 83.41 |
| v16f: the 2 full-data models of v16 only | | 83.02 |
| v17: v16 + the width-2.0 ConvNeXt pair, refitted matchup table (6 models) | **87.02** | 84.24 |
| v18: cleaned code, 1 ResNet pair + 4 ConvNeXt pairs (10 models), round-9 labels, refitted table | 86.59 | **84.82** |

The round-9 labels cover the test images, so the local test (never pseudo-labeled) understates
their gain; v18 was 0.43 below v17 locally but 0.58 above it on Kaggle.

The split twins are worth keeping: each recipe's two runs (different seed, slightly different data)
make partly different mistakes, and dropping them cost 0.39 on Kaggle.

Raichu (81.46) is cleared on Kaggle from v13c on. The ConvNeXt (`ARCH=cnx OPT=adamw LR=0.002
BS=256`, width 1.5, 40 epochs, level renderer) reaches 98.1% alone and scores 84.69 by itself, above v13c.

### Ensemble membership (measured on v13, local score)

| Dropped | Split members | Local |
|---|---|---|
| nothing | 11 | 83.13 |
| s0 (93% model) | 10 | 83.19 |
| three oldest ResNets | 8 | 83.49 |
| + end-to-end model | 7 | 83.73 |
| all legacy (keep level-renderer ResNets + 2 fit2 ResNets) | 5 | 84.26 |

Flat-weight ensembles reward diverse members only while they are comparably strong. Once the
level-renderer models reached 97.4-97.6%, every weaker member's equal vote added more wrong votes
than diversity. Then (both halves of the local test agree):

| Members | Local | Tune / confirm halves |
|---|---|---|
| 1 ConvNeXt | 84.69 | 85.17 / 84.23 |
| 3 level-renderer ResNets | 84.69 | 84.59 / 84.80 |
| 3 ResNets + 1 ConvNeXt | 86.39 | 86.61 / 86.17 |

### Local score vs Kaggle

| Build | Local | Kaggle | Gap |
|---|---|---|---|
| v3 era | 71.4 | 69.71 | 1.7 |
| v10 | 80.15 | 78.70 | 1.45 |
| v13 | 83.13 | 81.37 | 1.76 |
| v13c | 84.26 | 82.02 | 2.24 |
| v14s | 86.39 | 83.47 | 2.92 |
| v16 | 86.26 | 83.41 | 2.85 |
| v17 | 87.02 | 84.24 | 2.78 |
| v18 | 86.59 | 84.82 | 1.77 |

The gap grows with every choice made on the same 8,000 local rows (sharpening, view set, member
selection), because those choices fit the rows' noise. v18's smaller gap comes from the round-9
labels, which help on Kaggle but not locally (above). Decisions are now made on one half of the rows
and confirmed on the other (`pokewars evaluate` prints both halves); a single gap measurement has
about +-0.4 noise of its own.

### Re-tested settings

- sharpening power on v13c: 1.5 and 2 tie on both halves, 2.5 and 3 lose; `SHARP=2` stays
- near16 view set vs larger or per-model sets: no set beats it end to end
  (`experiments/notes/fableB_notes.md`)
- renderer variants on top of the level renderer: real-image ROT=60, 75% hard share and a 3:1 render
  share give no gain (`experiments/notes/fable10_notes.md`)

### Final round (night of Dec 6): composition, matchup refit, last screens

Composition, split models only, refitted matchup table, local score with the tune / confirm halves:

| Members | Local | Halves |
|---|---|---|
| v16: level-renderer ResNet + ConvNeXt | 86.46 | 86.83 / 86.09 |
| ResNet + width-2.0 60-epoch ConvNeXt (in place of the ConvNeXt) | 86.84 | 87.57 / 86.15 |
| v16 + a second ConvNeXt, same recipe (60 epochs) | 86.98 | 87.27 / 86.69 |
| v16 + the width-2.0 ConvNeXt | 87.02 | 87.73 / 86.35 |
| v16 + both extra ConvNeXts | **87.25** | 87.69 / 86.83 |
| two ConvNeXts, no ResNet | 86.42 | 87.13 / 85.75 |

More ConvNeXt seeds keep helping on both halves, and the ResNet still adds diversity, so the final
ensemble (v18) is one ResNet pair and four ConvNeXt pairs (`MODELS.md`). Single models: width-2.0
60-epoch ConvNeXt 98.19%, width-1.5 60-epoch 98.15% (98.04% at epoch 40), original width-1.5 40-epoch 98.11%.

Matchup refit: refitting the table on pseudo pairs inferred by two earlier ResNets lowers its
true-identity RMSE from 0.219 to 0.193 and raises the local score by 0.20 on both halves with frozen
classifiers (86.26 -> 86.46). A table refit on pairs from the v16 ensemble itself gains only 0.09.

Error analysis of v16 (local test): 119 wrong-pair rows (1.49%) carry 74% of the squared error; in
117 of them one image is wrong. 92% of the wrong images are hard-level (58% of all images), with
blur above 1 px in 51% (14% of controls) and rotation above 60 degrees in 47% (18%). Near-duplicate
silhouettes (dex 100/101/577/830, 963/964, 841/842; mask overlap 0.80 to 0.96) cause about 10%.

Screens that did not help (paired, same seed and starting point unless noted):

| Idea | Result |
|---|---|
| ConvNeXt weighted 1.5x to 3x in the average | worse on both halves (it is overconfident when wrong) |
| sharpening 1.5 to 3, top-k 10 to 40, reservation rounds 0 to 8, sigma 0.5 to 2 | flat or worse |
| shrinking predictions toward 5 | fitted scale 0.997: no effect |
| hard-level blur cap 1.1 -> 1.4 px (3-epoch fine-tune) | 97.61% vs 97.74% control |
| leaving dex 577 out of the renders, or trusting only uncontested assignments | near-duplicate cluster errors 29 and 31 vs 30 control |
| exact-only fine-tune (flips and 90-degree turns only, from the teammates' notes) | best 97.51% vs 97.65% before |
| two full-data models only (no split twins) | Kaggle 83.02 vs 83.41 |
| stochastic depth 0.1 in the ConvNeXt (60 epochs) | 98.29% vs 98.15%; not adopted, as it would mean retraining every ConvNeXt |

Cleaned-code retrain: the refactored package reproduces v16 exactly (local 86.26) and the saved
models' accuracy; a fresh ConvNeXt from it reaches 98.10% (the original recipe 98.11%), and the
fresh ResNet leads the original run early (82.4% vs 80.8% at epoch 5).

v11's two new pieces:
- level renderer (`src/fable10_render.py`, `RENDER=lv`): real images come in difficulty levels where
  rotation (to +-90), blur, contrast, shift, size and occlusion all get harder together; renders now
  copy that, from all 2,785 official-artwork and HOME silhouettes including alternate forms
  (`fable10_masks.npz`, equal render share per species). Single model 96.6% -> 97.4%
- near16 test-time views (`tta_views(x, "near16")`): flips x {identity, +-10 deg, zoom 0.9, blur,
  lower contrast, +-15 deg with zoom}; wider rotations hurt. +0.3 to +0.6 per model, +1.2 local
  on a 7-model ensemble

Cross-row pair reservation: each pair occurs once across train and test, so a pair one row claims
with high confidence is forbidden to every other row (`reserve` in `src/pipeline.py`). Soft
reservation instead multiplies each row's pair weight by the chance no other row owns the pair,
iterated 3 rounds; it beats hard reservation by 0.3 on the same models (`src/soft_run.py`).

## Pseudo labels

- round 4 (`src/joint_labels.py`): an unlabeled training image's evidence is multiplied across every
  battle it appears in, weighting candidate pairs by how well the matchup table fits the observed score
- round 5: adds the exact count of 67 unlabeled training images per id, and labels test images from
  their row's pair posterior instead of the image alone
- round 6 (`soft_run.py labels`): test images from soft-reservation posteriors
- round 9 (`artifacts/pseudo_labels_r9.npz`, 225,444 images including the test images): the labels
  every v18 run trains on

## Ideas that did not help (measured on held-out images)

| Idea | Result |
|---|---|
| less augmentation (rotation 0 or 15, no flips) | rotation 15 to 30 with flips is best |
| nearest-neighbour voting in embedding space | +0.08: a neighbour shares the true id only 94% of the time |
| pose-searched matching against the 3 source masks | no gain: blob shape dominates the match |
| fine-tune on clean images degraded to look noisy | +0.02 |
| ConvNeXt-style net with our SGD recipe | did not learn (1% at epoch 5) |
| 32 instead of 20 candidate ids per image | -0.05 |
| generative re-ranker fitting every top-5 candidate's masks | 76% vs 90% for the classifier |
| render-only pretraining, then fine-tune on real | 88.6% vs 91.8% for mixed batches |
| wide-rotation test-time views (+-45 to +-90) | lose to near16 |
| per-noise-level sharpening, geometric mean across models | within noise |

Reopened and later reversed: the ConvNeXt (failed only with our SGD recipe; works with AdamW and no
decay on its layer scales) and "legacy models add diversity" (true when models were similar, false
once one recipe clearly outclassed the rest).

## Lessons

- The largest gains came from modelling the organizers' generator: the source images (PokeAPI
  artwork + HOME, including alternate forms, found via deleted attribution files in the course repo)
  and the difficulty levels that tie rotation, blur, contrast and occlusion together.
- Re-test settled conclusions whenever the models change regime; both reversals above were
  conclusions from an earlier, weaker set of models.
- Judge changes by the end-to-end score on a held-out half, not by top-1 or NLL: a view set with
  the same top-1 scored 0.4 lower end to end.

Errors concentrate on the noisiest images (99.5% on the cleanest tenth, about 90% on the noisiest),
and same-recipe models share most of their errors (`experiments/notes/fable_notes.md`).
