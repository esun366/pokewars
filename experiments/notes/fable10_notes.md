# fable10 notes

All numbers are on the local split (8,000 held-out rows, 15,541 held-out images) unless a line says
otherwise. Scripts are `src/fable10_*.py`. Scratch: `~/.eric/scratch/eric-agent-scratch-2026-12-06-fable10`.

## Baseline and what 83 needs (`fable10_base.py`)

- Flat mean of the six local probs files, sharpened by 2, `T_split_hc.npy`, soft reservation:
  RMSE 0.9123, score 79.19, per-image top-1 96.29%, pair accuracy 96.31%. 80% of the squared error
  is on rows with a wrong pair. Single `probs_s191_split_locfit2.npz`: 77.63 (96.00%)
- Truth is in the top 2 / 3 / 5 / 10 / 20 for 98.01 / 98.53 / 99.07 / 99.49 / 99.77% of images
- Oracle: swap the truth to the top inside the top-k: top-2 80.64, top-3 81.91, top-5 83.33, top-10
  86.07, all 89.54. Fix a random 25% / 50% of wrong images: 80.56 / 83.34
- So 83 needs about half of the ensemble's wrong images fixed (top-1 about 98.2%)

## The sources are art + HOME + HOME female + ALTERNATE FORMS

- `masks2.npz` holds the 1,025 base files of `other/official-artwork` and `other/home` plus 102
  female files. The real images also come from the alternate forms (PokeAPI pokemon ids above
  10000: megas including the Z-A megas, gmax, regional forms, totems, ...), labeled as the base
  species: 322 art files and 310 HOME files
- Proof (`fable10_formcheck.py`): `cls_s191`, which never saw a form render, classifies fitted
  renders of the form masks as the base species at 96.1% (art forms) and 96.4% (HOME forms); base
  art 99.0%, base HOME 98.9%, female 99.4%. Non-sources score about 50% (round 7). By kind: mega
  97, gmax 96, alola 95, galar 98, hisui 97, totem 97, other 95
- The named variant files (`201-b.png`, `586-autumn.png`, `676-star.png`, ...; 191 + 194) are NOT
  sources: where the outline differs from the base they score 0% (`fable10_namedcheck.py`)
- 224 species (22% of images) have forms. Their held-out error is 5.4% against 3.3% for the rest
  (6-model mean): 31% of all errors. Alola 9.4%, hisui 9.1%, gmax 7.0% (`fable10_forms.py`)
- `fable10_masks.npz` (2,785 rows; keys as `masks2.npz` plus `name`; sources 0 art, 1 HOME, 2
  female, 3 art form, 4 HOME form) is a drop-in for `SYNTH=`. `fable10_maskw.npy` gives every
  species the same render share (`HARD=`). Built by `fable10_masks.py` and `fable10_maskw.py`

## The generator stretches the mask along its own axes

- `fable10_affine.py`: continuous fit of the true species' masks to 400 clean labeled images. With
  blur 0.6 px and the full mask set, the similarity fit reaches median correlation 0.960 (round 7
  had 0.88 with a grid search)
- A free affine fit gives a singular-value ratio of 1.08 at the median and 1.18 at the 95th
  percentile. The stretch lies along the mask's own axes (rows of the fitted matrix are orthogonal:
  median |cos| 0.014), is independent of the mask's bounding-box shape (correlation 0.06), and
  log(sx/sy) has sd 0.093, 5th to 95th percentile -0.14 to +0.15
- `fable10_render.py` = `fable9_render.py` + `aspect=0.15` (log-uniform, before rotation)

## Renders are easier than real images at the same noise level

- `cls_s191` (trained on fitted renders): real held-out 95.84% (2 views), by noise decile, noisiest
  first: 89.5 91.4 93.4 94.9 95.9 96.8 98.3 99.2 99.6 99.4. Fresh fitted renders of
  `fable10_masks.npz`: 98.67%; 96.1 98.0 98.3 98.8 98.2 99.1 99.4 99.5 99.5 99.3
- So the information is there (render accuracy 99%) and the remaining gap is renderer fidelity on
  the noisy half
- A stronger real-vs-render net (`fable10_disc.py`, width 0.5, 10,000 steps) reaches 78.8%. The
  real images it is surest about are sharp, dark and clean; the renders it is surest about are
  blurred, gray or cropped

## Forms A/B (`fable10_ft.py`)

Matched fine-tunes of `cls_s191_split_locfit2.pt`: 4,000 steps of 256 real + 256 renders, SGD 0.01
cosine, EMA 0.999, same seed; held-out top-1 with 2 views.

| arm | top-1 | form species | others | fixed / broke |
|---|---|---|---|---|
| start | 95.84 | 93.52 | 96.50 | |
| A: `masks2.npz`, fit2 renderer | 95.89 | 93.46 | 96.58 | 64 / 56 |
| B: `fable10_masks.npz` + `fable10_maskw.npy`, fit2 renderer | 96.05 | 94.34 | 96.53 | 99 / 67 |

## The real generator has difficulty levels (`fable10_inv.py`, `fable10_sev.py`)

- `fable10_inv.py` fits each image with its TRUE species' masks: flip, rotation, sx, sy, shift and
  blur by gradient ascent on the correlation from 26 starts per mask, then levels, shading, noise,
  specks and occlusion by regression. On fit2 renders it recovers the known settings (rotation
  +-50, size 0.72 to 1.4, blur 0.38 to 0.85 for a true 0.4 to 0.75, noise 11 to 36) and shows no
  trend with noise
- On 1,920 labeled real images, by decile of estimated noise (cleanest to noisiest):
  - |rotation| median 16 -> 46 degrees, 90th percentile 26 -> 83
  - blur sigma median 0.41 -> 0.80 px, 90th 0.51 -> 1.35 (2.0 in the last decile)
  - shift (larger axis) median 0.18 -> 0.34; size median 0.85 -> 1.04
  - contrast median 141 -> 95; specks 6 -> 24 per image
  - unchanged: aspect (log-uniform +-0.15), background 186 to 221, shading
- The noise histogram has three plateaus (10 to 16, 17 to 24, 25 to 36): about 11% easy (rotation
  +-30), 34% medium (+-57), 55% hard (+-90)
- The source canvas is not used: fitted size does not follow the share of the canvas the sprite
  fills (correlation 0.01 art, -0.10 HOME; `fable10_canvas.py`). Cropping to the bounding box is right
- `render_lv` in `fable10_render.py` draws a level, then every knob from that level's range. The
  estimator run on its renders reproduces the real table by decile (first try: all columns within
  about 10%; then blur, shift and level shares adjusted)
- `cls_s191` on `render_lv` renders of the base masks: easy 99.8, medium 99.7, hard 91.8 (94.9
  without occlusion). Real held-out images in the hard half: about 93 to 94. fit2 renders: 96 to 98
- `render_emp` (pose and levels copied from a real image's fit) came out too hard (90.0% overall,
  74% in the noisiest decile): fit errors on noisy images pile up in the table. Not used

## Generative re-ranker: fourth failure (`fable10_match.py`)

200 held-out images with ensemble max prob under 0.9, top-5 candidates, continuous fit of every
candidate's masks (rotation +-90, aspect, blur). Classifier 90.0% on the sample; best correlation
alone 76.5%; fixed 4 of 12 classifier errors, broke 31 of 180; every blend weight loses. A wrong
species with a free pose fits a noisy image almost as well as the right one.

## Level renderer A/B (`fable10_ft.py`, same setup as the forms A/B, start 95.84%)

| arm | top-1 | form species | others | fixed / broke |
|---|---|---|---|---|
| C: B + aspect stretch 0.15 (fit2 renderer) | 96.13 | 94.40 | 96.62 | 108 / 63 |
| D: `fable10_masks.npz` + weights + `render_lv` | 96.53 | 94.78 | 97.02 | 187 / 81 |
| E: D + clean real images degraded to the hard level (`DEGRADE=0.5`) | 96.60 | 94.48 | 97.19 | 199 / 82 |
| F: D with 128 real + 384 renders | 96.33 | 94.31 | 96.90 | 181 / 105 |

- D by noise decile, noisiest first: 91.8 93.1 94.2 96.1 96.8 96.8 98.3 99.1 99.6 99.4 (start: 89.5
  91.4 93.4 94.9 95.9 96.8 98.3 99.2 99.6 99.4). D was still rising at step 4,000
- `cls_s191` on `render_lv` renders by the real noise deciles: 87.5 89.0 91.6 91.7 94.1 96.2 99.3 99.2
  99.7 99.5, close to its real numbers; after arm D the same renders score 96.1%, so matched renders
  are about as hard as real images and no longer a 99% task
- Occlusion (`occ3/occ5/occ7` in `fable10_inv.py`: mean residual over a k x k window inside the
  silhouette, share of images above 0.6). Real easy / medium / hard: 3x3 30 / 42 / 42%, 5x5 6 / 19 /
  19%, 7x7 0 / 5 / 6.5%. Renders with 40% and sides 3 to 9 at every level: 32 / 31 / 30%, 20 / 17 /
  14%, 7 / 7 / 4.5%. `LV` now has `occ_p` 0.40 / 0.55 / 0.55 and half sides up to 2.6 / 4.0 / 4.5
- Real-vs-render discriminator accuracy: fit2 78.8%, `render_lv` 72.7% (before the occlusion change)
- `fable10_classify.py` = `classify.py` + `RENDER=lv`

## More screens on the level renderer (start 95.84%, same fine-tune setup)

| arm | top-1 | fixed / broke |
|---|---|---|
| G: control with per-level occlusion and centred shifts (current `LV`) | 96.59 | 192 / 76 |
| H: G with real-image `ROT=60` instead of 30 | 96.54 | 193 / 85 |
| I: G with level shares 5 / 20 / 75% in the training renders | 96.60 | 202 / 85 |

Larger real-image rotation and a hard-heavy render mix do not help. A subclass head (one output per
silhouette, `SUB=1` in `fable10_ft.py`) is written but not measured.

`fable10_ks.py` (22 per-image statistics, real against `render_lv`, per level): after taking the
pixels that land on 245 by noise off the bright speck count, the largest KS distance is 0.07 over
all images and 0.11 inside the hard level. The discriminator still reaches 73.6%, so what is left
is not in these statistics.

## ConvNeXt with AdamW (`fable10_classify.py`, `OPT=adamw`)

`ARCH=cnx OPT=adamw LR=0.002 BS=256 WIDTH=1.0`, `render_lv`, `fable10_masks.npz` + weights,
`pseudo_r7.npz`, 12 epochs from scratch, seed 7: held-out top-1 (small TTA) 94.58% at epoch 5,
96.69% at epoch 10, 96.77% at the end. `locfit2` (ResNet width 1.5, 30 epochs, fit2) is 96.00%.
One seed, no matched ResNet control. The old `ARCH=cnx` failure was the SGD recipe: the 1e-6 layer
scales never moved. 5-epoch pilots are useless: the ResNet control reached 1.3% in 5 epochs.
