# Models behind the final submission

Ten classifiers from two recipes: one ResNet pair and four ConvNeXt pairs, each pair a split run
(local test images held out, used for the local score) and a full-data run. The submission (v18)
averages all ten; the local score uses the five split runs. configs/final.toml lists them, and
`pokewars run configs/final.toml` trains them and builds the submission. v18 scored local 86.59
(tune 86.29 / confirm 86.89) and Kaggle 84.82.

Why these two recipes: the level-renderer ResNet reaches 97.4 to 97.6% held-out top-1 and the
ConvNeXt 98.1%, far above every older recipe. Dropping all older, weaker members raised the
local score from 83.13 to 84.26, because with equal weights each weaker member adds more wrong
votes than diversity. The two architectures make different errors, so the pair of recipes beats
either alone (84.69 each); more seeds of the same ResNet recipe added only about 0.1
(EXPERIMENTS.md, "Ensemble membership"), while two more ConvNeXts raised the split-only score
from 86.46 to 87.25 on both halves (EXPERIMENTS.md, "Final round"), hence four ConvNeXt pairs.

## Members

The runs of the cleaned code (configs/final.toml), all on the round-9 pseudo labels:

| Run | Recipe | Seed | Data | Labels | Epochs | Held-out top-1 |
|---|---|---|---|---|---|---|
| runs/level_resnet/321-split | level_resnet | 321 | split | pseudo_labels_r9.npz | 80 | 97.58% |
| runs/level_resnet/322-full | level_resnet | 322 | full | pseudo_labels_r9.npz | 80 | |
| runs/convnext/331-split | convnext | 331 | split | pseudo_labels_r9.npz | 40 | 98.10% |
| runs/convnext/332-full | convnext | 332 | full | pseudo_labels_r9.npz | 40 | |
| runs/convnext/341-split | convnext | 341 | split | pseudo_labels_r9.npz | 40 | 97.97% |
| runs/convnext/342-full | convnext | 342 | full | pseudo_labels_r9.npz | 40 | |
| runs/convnext/351-split | convnext | 351 | split | pseudo_labels_r9.npz | 40 | 98.15% |
| runs/convnext/352-full | convnext | 352 | full | pseudo_labels_r9.npz | 40 | |
| runs/convnext/361-split | convnext | 361 | split | pseudo_labels_r9.npz | 40 | 97.96% |
| runs/convnext/362-full | convnext | 362 | full | pseudo_labels_r9.npz | 40 | |

Full-data runs train on the local test images, so they have no held-out top-1. The 351 and 361
values were computed afterwards from their saved probs.npz.

To add a member, append a `[[member]]` to configs/final.toml and a row here.

History: v17 (local 87.02, Kaggle 84.24) was v16 plus the width-2.0 ConvNeXt pair and a refitted
matchup table, from the original scripts. The v16 build came from the original scripts
(`src/classify.py`, commit `f125a2a`), with the same recipes as environment settings
(level-renderer ResNet `SYNTH=fable10_masks.npz HARD=fable10_maskw.npy RENDER=lv PHOTO=0 NOISE=0
LS=0 EMA=0.999 ROT=30 SCALE=0.08 WIDTH=2.0 DEPTH=3`, 80 epochs; ConvNeXt the same plus `ARCH=cnx
OPT=adamw LR=0.002 BS=256 WIDTH=1.5 ROT=25`, 40 epochs): lvdsplit/lvdfull (seeds 221/222, round-7
labels, re-predicted with near16 views) and cnxsplit/cnxfull (271/272, round-8 labels; the
round-7 and round-8 label files are in git history, commit `7ff5017`). Through the cleaned code
their probs give local 86.26 with the old split table and 86.46 with the shipped one.

## Score tables

`artifacts/table_split.npy` and `artifacts/table_full.npy` were fitted by `pokewars matchup split`
and `full` on the labeled pairs plus `artifacts/pseudo_pairs_split.npz` and
`artifacts/pseudo_pairs_full.npz`. Those pairs came from `pokewars pseudo-pairs` with the probs of
two earlier ResNets (cls_s191_split_locfit2 and cls_s192_split_locfit2b, near16 views) and the
previous tables (T_split_hc, T_full_hc), so they are shipped inputs and cannot be regenerated bit
for bit. True-id RMSE of the split table on the local test rows: 0.1933 (previous table 0.2193).
