# fableB notes: inference-time gains

All numbers are on the local split (8,000 held-out rows, 15,541 held-out images). Scripts are
`src/fableB_*.py`. End-to-end scores use `T_split_hc.npy` and soft pair reservation on CPU
(`src/fableB_soft.py`, a copy of `soft_reserve` that takes top-20 arrays; it reproduces 79.19 for
the flat 6-model mean of `fable10_base.py`). Gains carry a paired bootstrap 95% interval over the
8,000 rows. The scratch folder is deleted; every number can be regenerated from the scripts, which
take a scratch folder as their first argument.

"View" = one transformed copy of the image fed to the classifier. TTA = test-time augmentation,
the mean of the class probabilities over a set of views.

## Result: the `near16` view set, +1.2 points

`near16` = both mirror states x {identity, +10 deg, -10 deg, zoom 0.9, Gaussian blur sigma 0.6 px,
contrast x0.8 around the image median, (+15 deg, zoom 0.9), (-15 deg, zoom 0.9)}, plain mean of
probs. Code: `aff`, `blur`, `contrast` in `src/fableB_views.py`, recipe in `src/fableB_pred.py`.

Held-out top-1, probs file -> near16 (the s191 file equals my "small" to 0.0025; the s9 file does
not; the other files were not compared):

| model | file | near16 |
|---|---|---|
| s191 | 96.00 | 96.35 |
| s192 | 95.80 | 96.31 |
| s51 | 95.97 (my "small") | 96.36 |
| s151 | 95.34 | 95.73 |
| e2e | 95.68 | 96.00 |
| s10 | 94.82 | 95.11 |
| s9 | 94.31 | 95.20 |
| s0 | 91.71 | 93.00 |

End to end, held-out rows re-predicted with near16, test and unlabeled rows left on the old files
(`fableB_ens2.py`):

| ensemble | files | near16 | gain (95% interval) | pair accuracy |
|---|---|---|---|---|
| s191 + s9 | 78.10 | 79.67 | +1.57 (0.82 to 2.38) | 96.27 -> 96.67 |
| 6 models | 79.19 | 80.35 | +1.17 (0.45 to 1.82) | 96.31 -> 96.77 |
| 7 models (6 + s192) | 79.49 | 80.72 | +1.23 (0.45 to 1.91) | 96.50 -> 96.96 |

With the plain mean of probs, sharpening power 2 stays best in every case (1.5 and 2.5 are 0.05 to
0.2 lower).

Scope of these numbers: near16 was chosen among the recipes compared on these same 8,000 rows
(the others gained +0.9 to +1.6 on s191+s9), so the +1.2 is a little optimistic.

Every image on near16 (`fableB_full.py`, single model s151, with the main session's
`probs_s151_split_locr6_n16.npz`, which matches my near16 to 0.0037 on held-out rows): old file
75.73, held-out rows on near16 77.43, every image on near16 77.63. Re-predicting the test and
unlabeled rows adds +0.20 (0.05 to 0.40) on top. Not measured: the full ensemble with every image
on near16.

Larger sets at ensemble level (held-out rows, plain mean, sharp 2):

| ensemble | near16 | near24 (near16 + 2 px shifts) | near32 |
|---|---|---|---|
| 6 models | 80.35 | 80.28 | 80.11 |
| 7 models | 80.72 | 80.70 | 80.47 |

## What the view search showed (`fableB_views.py`, `fableB_tta.py`, `fableB_tta2.py`)

64 views cached per model (s191, s51, s9) on the held-out images, then searched offline.

- Wide rotations lose. s191 single views: identity 95.79, +-10 95.4 to 95.5, +-15 95.0 to 95.2,
  +-20 94.5, +-30 93.0, +-45 89.0, +-60 88.3, +-90 83.9, 180 64.6. Sets, mean of probs: flip 95.84,
  small 96.00, rot<=45 95.65, rot<=60 95.55, rot<=90 95.87, 8 right angles 95.61,
  small + 45/60/90 95.96. By noise decile rot<=90 matches small on the noisy deciles (89.8 91.3
  93.7 against 90.2 91.3 93.7), so the hard, widely rotated images do not gain either
- What helps is many small, different changes: turns of 10 degrees, zoom-out, light blur, lower
  contrast. Zoom-in 1.2 (89.6), median filter (93.3), blur 0.8 (91.2) are bad single views
- Oracle: some view is right for 99.27% of images, but the most confident view scores 96.11 and
  weighting views by max prob (power 1 or 3) changes top-1 by under 0.1 and the score by nothing
- The end-to-end score moves much more than top-1 or NLL predict. On s191+s9: flip 77.1,
  {0, +-10} 78.8, + zoom 0.9 79.2, + blur 79.5, + contrast 79.5, near16 79.67; small scores 78.10
  at model-mean top-1 96.12 against near16's 96.52. A 6-view set picked by held-out NLL (+5 deg, zoom 0.95, blur 0.4) has the best
  NLL (0.185 against 0.196) and the same top-1, and scores 79.25. Judge view sets by the
  end-to-end score

## near16 is on a plateau (`fableB_views2.py`, `fableB_tta3.py`, `fableB_tta4.py`, `fableB_tta5.py`)

Second cache: 32 near-identity flip pairs (turns of 5 and 10, zooms 0.85 to 0.95, blur 0.4 to 0.8,
contrast 0.7 to 0.9, 1 px shifts, pairs of these). s191+s9 end to end against near16 (the near24,
near32 and 64-view rows used views weighted by max prob ** 3; the rest the plain mean):

| change | gain (95% interval) |
|---|---|
| near24 (near16 + 2 px shifts), near32 | -0.5, -0.5 |
| all 64 views of the first cache | -0.7 |
| all 32 near-identity pairs | +0.03 (-0.23 to 0.30) |
| near16 + {+-5 deg, zoom 0.95, blur 0.4} | +0.02 (-0.26 to 0.32) |
| near16 + contrast-and-turn pairs | -0.15 (-0.37 to 0.06) |
| near16 without blur / contrast / zoom | -0.10 / +0.05 / -0.10 |
| (+-10, zoom 0.9) in place of (+-15, zoom 0.9) | -0.30 (-0.62 to -0.01) |
| per model: s9 without blur; s9 with blur swapped for contrast + turn | -0.02; +0.03 |

Greedy extension of near16 by the end-to-end score itself, from 48 candidate pairs: views picked
on one half of the rows (+0.48 and +0.94 there after 4 picks) give -0.05 and -0.57 on the other
half, and the two halves pick different views. Nothing beats near16; use one set for every model.

## Other ideas, measured

- Seventh member: 6 models + `probs_s192_split_locfit2b.npz` 79.49 against 79.19 (+0.30, 0.09 to
  0.52). `cls_s51_split_r4split.pt` has no probs file and is as strong as s191: add it
- Sharpening power per noise decile (`fableB_calib.py`): the NLL-best power is 1.5 on the two
  noisiest deciles and 2 to 2.5 elsewhere, but end to end it is -0.08 (-0.30 to 0.13); every
  linear schedule loses 0.07 to 0.27
- Power as a function of the image's max prob (`fableB_calib2.py`): -0.65 to +0.02
- Tail-keeping mixture, 0.9 x power 2 + 0.1 x power 0.5: +0.16 (-0.06 to 0.44), not significant
- Geometric mean across models: -0.05; sqrt(arithmetic x geometric): +0.07 (-0.13 to 0.26)
- Member weights (`fableB_ens.py`): dropping any model changes -0.67 to +0.05, doubling any
  changes -0.47 to +0.09. Flat weights stay
- Reservation rounds 1 / 3 / 5: 79.27 / 79.19 / 79.18. Top-k 12 / 20 / 28: 78.88 / 79.19 / 79.19

## Where the remaining error sits (`fableB_diag.py`, 7 models with near16, score 80.72)

- 243 rows (3.04%) have the wrong pair and carry 80.3% of the squared error (RMSE 4.34). 226 of
  them have exactly one wrong image, 13 both, 4 neither
- The truth pair is among the 20 x 20 candidates for 216 of the 243, with median weight 0.11. It
  is outside the candidates for 27 rows (11.1% of the squared error)
- Reservation rescues 287 rows where an image top-1 is wrong (pair wrong on 340 rows before
  reservation, 243 after) and lowers the truth weight by over half on only 2 rows
- The pair confidence is calibrated: bins 0.5 to 0.7, 0.7 to 0.9, 0.9 to 0.97, 0.97 to 0.995 are
  right 50%, 75%, 91%, 99% of the time. Rows with both images right have RMSE 0.33 (14% of the
  squared error); the table itself is 6.4%
- So the pair stage uses its inputs well, and what is left is identity information the image
  probs do not hold. Inference-time changes other than the view set moved the score by under
  0.2 points. 83 needs better classifiers
