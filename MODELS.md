# Models behind the final submission

Four classifiers from two recipes, each recipe run as a pair: a split run (local test images
held out, used for the local score) and a full-data run. The submission averages all four; the
local score uses the two split runs. configs/final.toml lists them, and
`pokewars run configs/final.toml` trains the missing runs and builds the submission.

Why these two recipes: the level-renderer ResNet reaches 97.4 to 97.6% held-out top-1 and the
ConvNeXt 98.1%, far above every older recipe. Dropping all older, weaker members raised the
local score from 83.13 to 84.26, because with equal weights each weaker member adds more wrong
votes than diversity. The two architectures make different errors, so the pair of recipes beats
either alone (84.69 each); more seeds of the same ResNet recipe added only about 0.1
(EXPERIMENTS.md, "Ensemble membership").

## Members

| Run | Recipe | Seed | Data | Labels | Epochs | Original probs file |
|---|---|---|---|---|---|---|
| runs/level_resnet/221-split | level_resnet | 221 | split | pseudo_labels_r7.npz | 80 | probs_s221_split_lvdsplit_n16.npz |
| runs/level_resnet/222-full | level_resnet | 222 | full | pseudo_labels_r7.npz | 80 | probs_s222_h0_lvdfull_n16.npz |
| runs/convnext/271-split | convnext | 271 | split | pseudo_labels_r8.npz | 40 | probs_s271_split_cnxsplit.npz |
| runs/convnext/272-full | convnext | 272 | full | pseudo_labels_r8.npz | 40 | probs_s272_h0_cnxfull.npz |

To add a member, append a `[[member]]` to configs/final.toml and a row here.

Notes:

- The original runs used `src/classify.py` (commit `f125a2a`) with environment settings:
  level-renderer ResNet `SYNTH=fable10_masks.npz HARD=fable10_maskw.npy RENDER=lv PHOTO=0
  NOISE=0 LS=0 EMA=0.999 ROT=30 SCALE=0.08 WIDTH=2.0 DEPTH=3`, 80 epochs; ConvNeXt the same plus
  `ARCH=cnx OPT=adamw LR=0.002 BS=256 WIDTH=1.5 ROT=25`, 40 epochs. configs/level_resnet.toml
  and configs/convnext.toml hold these values. The cleaned code changes the weight averaging and
  the augmentation library (README.md, "Changes from the original code"), so the four runs are
  being retrained with it.
- lvdsplit and lvdfull predated near16 at training time; their `_n16` files were re-predicted
  with the near16 views afterwards. `pokewars train` writes near16 probs directly.
- `render.LEVELS` holds the per-level occlusion settings introduced after lvd. Whether lvd was
  trained with them or with the earlier single setting (rate 0.4, half sides 1.5 to 4.5 px at
  every level) is to confirm.
