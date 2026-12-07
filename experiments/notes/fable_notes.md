# Gap analysis: from ~71 to 85-90

All numbers are from the local split (8,000 held-out labeled rows, 15,541 held-out images,
`split.npz`) unless a line says otherwise. Scripts are `src/fable_*.py`, run on CPU with
`CUDA_VISIBLE_DEVICES="" ./run.sh src/<script> <scratch dir>`. The classifier probabilities used
here are the mean of the three local files (`probs_s0_split.npz`, `p_small_c45local.npz`,
`probs_s10_split_c45wsl.npz`), sharpened by power 2: 95.24% per-image top-1 and RMSE 1.314 end to
end (score 70.0, bootstrap 95% interval 1.234 to 1.385). That is a little worse than the 4-model
24-view file (95.6%, 1.24), so read the numbers below as differences, not as absolute scores.
The interval is wide: a local difference under about 0.05 RMSE on these 8,000 rows is noise unless
it is a paired comparison.

Terms: "pair exclusion" means removing candidate id pairs that cannot be the answer because the
pair already occurs in another row. "Interior row" means a row whose score is not exactly 0 or 10.

## What the target needs

- Score 90 needs RMSE 0.438. That is below the 0.46 we get with TRUE ids, so the top teams have
  both near-perfect identity and a better matchup model
- Score 85 needs RMSE 0.657 on Kaggle, about 0.58 locally after the 1.7-point optimism
- Total squared error splits as matchup error (0.21 at RMSE 0.46) plus identity error (1.52 now).
  For 85, identity error must fall to about 0.13, a 12x cut. For 90, both parts must shrink

## Findings

### 1. Identity is the right target, and nothing softens a wrong identity

- Identity is sufficient. Out-of-fold residuals of the true-id matchup model (184,800 rows) have
  correlation 0.0005 between two rows that share the same image, against 0.0008 for two rows that
  share the id but not the image. Correlation of the residual with image-level silhouette area or
  pixel spread (as deviation from the id mean) is 0.002. The score does not depend on anything in
  the image beyond the id (`fable_oof.py`, `fable_resid.py`)
- Confusions are not between similar fighters. RMS difference between the matchup rows of the
  true id and the confused id is 5.5 (median 5.7); for random id pairs it is 5.6 (median 5.7). A
  wrong image costs as much as a random guess
- Confusions are diffuse: 740 wrong images fall on 681 distinct id pairs; the 50 most common
  pairs cover 15% of errors. There is no short list of look-alikes to special-case
- Errors follow image noise. Error rate by decile of contrast/noise runs from 10.8% (noisiest) to
  0.5% (cleanest); the noisiest 20% of images hold 43% of the errors
- Hedging: the expected-value prediction is the right form (hard argmax ids give 1.80 against
  1.31). Calibration costs a little: predicted mean squared error 1.41 against 1.73 realized, with
  the middle-confidence rows overconfident after sharpening by 2 (for example predicted 5.6,
  realized 8.2). Sharpening 1.5 and 2 tie (1.3139 and 1.3144), geometric pooling gives 1.308. No
  large gain is hiding in calibration
- Confidence matters even when the top id is right. Setting every wrong image to the truth but
  leaving the other images' probabilities as they are gives 0.609, not 0.46. Rows where both top
  ids are right still have RMSE 0.611

Oracle ladder (`fable_ident.py`; a random share of wrong images set to the truth, matchup table
unchanged at 0.46):

| per-image top-1 | RMSE | local score |
|---|---|---|
| 95.2% (now) | 1.314 | 70.0 |
| 96.4% | 1.196 | 72.7 |
| 97.6% | 1.018 | 76.8 |
| 98.8% | 0.846 | 80.7 |
| 99.5% | 0.711 | 83.8 |
| 100% (soft probabilities elsewhere) | 0.609 | 86.1 |
| true ids, hard | 0.460 | 89.5 |

A perfect re-ranker inside the classifier's top-k gives: top-2 1.097 (75.0), top-3 1.012 (76.9),
top-5 0.866 (80.3), top-10 0.728 (83.4). The true id is in the top-10 for 99.2% of images and in
the top-20 for 99.6%.

The three models share most errors: 1,289, 838 and 805 wrong images each, 518 wrong in all three,
740 wrong after averaging. More seeds of the same recipe will not get to 99%.

### 2. Dataset structure

Checked and real (`fable_struct.py`, `fable_test.py`):

- Every id has exactly 157 labeled train images and exactly 67 unlabeled train images
  (160,925 = 1025 x 157; 68,675 = 1025 x 67). The classifier's top-1 counts on the unlabeled pool
  have standard deviation 3.5 around 67, all of it classifier error
- Train images are used round-robin: 160,444 images appear in 2 rows, 68,978 in 3, 178 in 1
- Test pairs obey the rules. On the 81% of test rows where both images are confident, the first
  id is smaller in 99.56%, and only 1.44% of pairs already occur in train. Test pairs do not
  repeat: 65,074 confident pairs hold 65,008 distinct ones, where free repetition would give
  about 7,800 collisions
- No shift between the local held-out images and the test images. With the one model that never
  saw test pseudo labels (`probs_s0_split.npz`, `fable_shift.py`), max-probability quantiles
  match: median 0.868 against 0.869, share under 0.5 is 19.0% against 18.7%

Checked and absent:

- Test image counts per id are NOT fixed. Top-1 counts over the 160,000 test images have standard
  deviation 13.4 (Poisson would be 12.5), against 3.5 on the pool with exact counts. A global
  assignment with per-id capacities cannot fix test images
- Labeled pairs are a uniform sample: per-id degree has standard deviation 15.4 against 15.3 for
  binomial sampling; the observed share is flat (0.35 to 0.36) across all ten deciles of the id
  distance
- Row order and image index carry no id information beyond the first-id-smaller rule. PNG files
  hold only IHDR, IDAT and IEND chunks

The pair exclusion is a strong lever and we use only part of it. RMSE as a function of the share
of first-smaller pairs excluded (true pair kept allowed; `fable_ident.py`):

| excluded share | RMSE |
|---|---|
| none | 1.411 |
| 34% (labeled train pairs, what `eval_combo.py` uses) | 1.314 |
| 48% (plus pseudo pairs of unlabeled rows) | 1.238 |
| 50% | 1.221 |
| 65% (all train pairs plus all other test pairs) | 1.126 |

On Kaggle the other 79,999 test rows exclude 15% more pairs, but `pipeline.py submit` only
excludes train pairs. `fable_excl.py` simulates this faithfully: 80,000 virtual test rows (the
8,000 real ones plus 72,000 labeled rows shown through random held-out images of the same ids),
train pairs covering 50.3%. Excluding pairs claimed by OTHER test rows moves RMSE on the 8,000 real
rows from 1.225 to 1.152 (soft claims, 3 rounds; hard claims at confidence 0.5 give 1.152; knowing
all other test pairs exactly gives 1.120). That is about +1.7 score points with no training, and
the local split cannot see it because 8,000 rows exclude only 1.5% of pairs.

The exact count of 67 helps only the unlabeled pool. With true per-id counts as capacities on the
held-out images (about 15 per id), scaling the probabilities to meet the counts lifts top-1 from
95.24% to 96.15% (`fable_bal.py`).

### 3. Matchup ceiling

The residual of the true-id model is structure, not noise (`fable_resid.py`, out-of-fold over all
184,800 labeled rows, single-seed baseline at RMSE 0.532):

- Sampling noise is tiny. If a score is 1,024 independent battles the noise floor is RMSE 0.08
  (mean squared error 0.006 against 0.283 observed)
- Rows with a score of exactly 0 or 10 are 33.7% of rows and 0.7% of the squared error. Interior
  rows have RMSE 0.65. Rows with absolute residual over 1 are 72% of the squared error
- No id dominates: the worst 50 ids touch 15% of the squared error
- Type immunity is badly modeled. Rows where the first id's best type multiplier against the
  second is 0 (3,156 rows, 1.7%) have RMSE 1.28 and bias +0.44, against 0.50 for neutral rows.
  They carry about 10% of the squared error. A linear fit of the residual on stats and the type
  multipliers explains only 0.9%, so the miss is in type-by-type interactions, not in main effects
- Speed order shows no step: mean interior residual +0.04 when the first id is faster, -0.05 when
  slower

Fix, measured (`fable_matchup.py`, same split, same train rows and pseudo pairs, CPU):

| model | val RMSE with true ids |
|---|---|
| my CPU copy of the `matchup.py --real` recipe, dim 16, 2 seeds | 0.506 |
| `T_split_realps.npy` on disk | 0.460 |
| + learned 18x18 type table and a term per type-multiplier level (`tt`), 2 seeds | 0.402 |
| `tt` + per-id offence and defence terms per type (`tt_it`), 1 seed | 0.415 |

The `tt` variant adds, to the logit, G[type of a, type of b] summed over the type slots of both
sides, minus the same with a and b swapped, plus g(level of the real multiplier a to b) minus
g(level b to a). The rank-16 bilinear term cannot represent an 18x18 type interaction; the table
can. Against the table on disk the gain is 0.460 to 0.402. Against my own copy of the recipe it is
0.506 to 0.402, so the gain over the file may grow once the file's own settings get the table
(I could not find those settings). With true ids, 0.402 is a score of 90.8. End to end at the
current classifier it moves 1.314 to 1.300, because identity error dominates. Per-id type terms
overfit (0.415).

Other variants, 1 seed each: `tt` with dim 32 gives 0.4006 (no real gain over 0.402). `tt` plus
symmetric terms (a constant, a per-id term and a rank-4 symmetric part, to catch a first-position
effect) gives 0.547, worse; they were unregularized, so this does not rule the effect out, but
nothing here suggests it. The MLP variant in the script did not finish on CPU: not measured.
I did not find the command that made `T_split_realps.npy`, so I cannot say why it beats my copy
of the recipe (0.460 against 0.506).

### 4. What limits the classifier

Scripts: `fable_noise.py`, `fable_degrade.py`, `fable_tpl.py`, `fable_modes.py`, `fable_ft.py`.

- The information is in the image. Per-pixel contrast over noise sigma is 2.3 at the 1st
  percentile of images, 4.2 at the median, 14 at the 99th. Background level 187 to 232,
  silhouette level 36 to 141, noise sigma about 11 to 39 gray levels (rough estimate), white
  specks on 1.3% of pixels at the median, black specks under 0.1%
- Noise and low contrast cause most of the misses. One saved model (`cls_s9_split_c45local.pt`,
  two views) scores 99.7% on the cleanest tenth of held-out images and 85.3% on the noisiest
  tenth. Clean held-out images it gets 99.1% right drop to 89.9% when I lower their contrast and
  add Gaussian noise to match the noisiest tenth (the real noisiest tenth is at 83.5%; my
  degraded copies came out slightly milder than the target: contrast 91 against 83, noise
  measure 22.4 against 23.7). So the same silhouettes in the same poses are recognized when
  clean and missed when noisy, and synthetic degradation reproduces the failure
- Current training never shows the model a degraded copy of a clean image. Evidence against the
  idea: in the 12-epoch sweep, turning the `NOISE` option on cost 0.7 to 1.5 points. That test was
  short, and the option adds up to about 17 gray levels of noise to every image, the noisy ones
  included, without lowering contrast. It is a weaker test of the idea, not a refutation
- One template per id does not work, with our own data either. I built a template per id by
  aligning and averaging 48 of its training images (rotation, flip, scale, shift search) and
  re-ranked the top-10: 59.6% top-1 alone, 12% on the images the classifier misses, and it lowers
  accuracy at every blend weight. This matches the 62% from official art. An id is not one
  silhouette: the PokeAPI folders for one species (front, back, home, showdown, older
  generations) differ in outline, `src/sprites.py` says the organizers name three sources and
  apply cropping and occlusion, and clustering an id's images by aligned correlation does not
  split them cleanly at 32x32 with this noise. I would not spend more on template matching

- Pilot of training on degraded copies: inconclusive (`fable_ft.py`). I fine-tuned the saved
  model on CPU for 500 steps of 64 images (0.09 epochs), once with degradation and once without.
  The fine-tune itself broke the model in both arms (93.6% before; 86.4% plain, 85.1% degraded,
  on 4,000 held-out images), and the degraded arm was not ahead on the three noisiest deciles
  (72.6% against 74.3%). I stopped both runs there. This neither supports nor rules out the
  idea; it needs a full-length GPU run

## Ranked experiments

Gains are in local RMSE on the 8,000 rows. "Measured" means a script here produced the number;
"projected" means read off the oracle ladder for an accuracy I have not shown we can reach.

1. Exclude other test rows' pairs when predicting the test set. Measured: 1.225 to 1.152
   (-0.073, about +1.7 points) in the 80,000-row simulation (`fable_excl.py`). No training.
   Change: in the submit step, sum the pair posteriors of all test rows into a claim table, give
   each row the allowed weight 1 - (claims by other rows) for every candidate pair, renormalize,
   repeat 3 times. Keep excluding all train pairs (labeled plus every recovered unlabeled pair).
   The gain shrinks as the classifier improves, because it only removes identity error
2. Add the learned type table to the matchup model. Measured: true-id RMSE 0.460 (table on disk)
   to 0.402 (`fable_matchup.py tt`; 0.506 for my copy without it). Worth +0.3 points today
   and +1.3 at perfect identity (89.5 to 90.8), so it is what makes 90 reachable at all. Minutes
   on a GPU: port the two terms into `src/matchup.py`, 5 seeds. Then try, in order: an MLP over
   [embedding, stats, type one-hots] of both sides on top of it (not measured here); dim 32
   (0.4006, no real gain alone); more train pairs from item 5
3. Pseudo-label test images from the pair posterior, not from the image alone. Measured
   (`fable_marg.py`): per-image top-1 97.0% against 95.2%; at confidence 0.9 it labels 93.7% of
   images at 99.5% precision, against 89.2% at 99.6%. The extra 4.5% are images the classifier
   cannot label by itself, so they are new information, where the current pseudo labels mostly
   confirm what the model already knows. With item 1 the posterior is sharper still. Use hard
   labels at 0.9 and the marginal as a soft target below (the `SOFT` option in `classify.py`
   takes a probs file). Two or three rounds. The label gain is measured; the classifier gain
   from training on those labels is not
4. Train the classifier on degraded copies of its cleaner images. Measured: degradation alone
   takes one model from 99.1% to 89.9% on the same images, and the noisy half of the images
   holds most errors (accuracy by decile: 85, 85, 88, 94, 93, 97, 98, 98, 99.5, 99.5). Not shown:
   that training on degraded copies helps. My CPU pilot was inconclusive and the old `NOISE`
   sweep points the other way (section 4). Recipe to test properly: with probability 0.5 to 0.7
   per image, pull pixel values toward the background level so contrast lands in 70 to 130, then
   add Gaussian noise so the total sigma lands in 22 to 40 (see `degrade` in `fable_ft.py`);
   never add noise beyond the data's range. Full-length run, EMA, same recipe otherwise. Judge it
   on accuracy by contrast/noise decile against a run without it, and stop if the three noisy
   deciles do not gain. Projected only: if the five noisy deciles reached 96 to 97%, overall
   accuracy would be about 97.5 to 98% and RMSE about 1.0 to 0.9 (score 77 to 79).
   A label-free form of the same idea is consistency training on all 389,600 images: the target
   is the ensemble's prediction on the image as given, the input is the degraded copy
5. Label the unlabeled pool exactly. Each id has exactly 67 unlabeled images, each image sits in
   2 or 3 rows with known scores, and pairs do not repeat. Scale the image probabilities so
   every id gets 67 images (measured on a comparable pool: 95.2% to 96.2% from counts alone),
   multiply by the score likelihood under T as `pipeline.py pseudo` does, and iterate. Target:
   all 79,200 unlabeled pairs for the matchup model (74,590 now) and 68,675 clean image labels
6. A second view of the input for diversity. The three models share 518 of their 740 ensemble
   errors, so more seeds add little. Feed a denoised copy (3x3 median, then 3x3 mean) as a second
   input channel, or train one model on denoised inputs only, and check error overlap before
   spending on a full run

Not worth the time, with the number that says so:

- Recalibrating probabilities: 1.219 against 1.222 for plain sharpening by 2 (`fable_calib.py`)
- Per-id count constraints on test images: test counts are not fixed (spread 13.4 against 3.5)
- Template matching, with official art or with templates built from our data: about 60% top-1
- Hedging between look-alikes: confused ids have unrelated matchup rows (5.5 against 5.6)
- Image features beyond identity: same-image residual correlation 0.0005

What 85 takes (projection from the ladder with the 0.402 table, not a measurement): 99.5%
per-image accuracy gives 0.677. Item 1 removed 13% of the identity error in the simulation; the
same share at 99.5% gives about 0.65, which is 85.2 locally and near 83.5 on Kaggle. So 85 on
Kaggle needs accuracy near 100% with sharp probabilities, not 99.5%. One caveat makes the ladder
pessimistic at the top: it sets wrong images to the truth but leaves the right-but-unsure images
soft (0.571 at "100%"), where a classifier that really reaches 99.5% would also be surer on those
(the floor is 0.402). I have measured gains for items 1 and 2 only, together about +2 points at
the current classifier. The rest of the distance is classifier accuracy from 95.5% to above 99%.
Items 3 and 4 are my best estimate of how to get most of it; nothing here shows 99.5% is
reachable.

## Reproducing

All scripts take the scratch directory as their first argument and write intermediates there,
not into the project. Order: `fable_cache.py` first (subsets the probs files). `fable_oof.py`
before `fable_resid.py`. `fable_matchup.py tt <dir> 2` before any run that takes `T_tt.npy`
(`fable_ident.py <dir> <dir>/T_tt.npy`, `fable_calib.py`). `fable_tpl.py` and `fable_modes.py` are
the negative template results. The scratch files are temporary and may be gone; every number
above can be regenerated from the scripts.

## Round 2: the noisiest images and the known source silhouettes

Scripts: `src/fable2_*.py`. Same held-out images and the same 3-model mean as above (not the
current 11-model ensemble), so read accuracies as relative.

### Is the noisy-image gap ambiguity or the model?

Model, as far as these checks can tell (`fable2_match.py` first block, `fable2_alike.py`):

- Ensemble by contrast/noise decile, noisiest first, top-1 / top-5 / top-10: 89.2 / 96.1 / 97.4,
  then 90.5 / 97.0 / 98.3, 90.7 / 98.0 / 98.6, 93.8 / 98.8 / 99.0, and 99.5 / 100 / 100 for the
  cleanest. A perfect re-ranker of the top-5 would add 7 points on the noisiest tenth
- Errors on the noisiest 30% of images (461) do not go to look-alikes. Likeness of two species =
  best correlation of their blurred 16x16 source masks over the 3x3 source pairs and a flip. The
  confuser is the single most alike species in 2.6% of errors, among the 10 most alike in 8.2%,
  among the 50 most alike in 21%. On the cleaner 70% the same shares are 7.2%, 18.6% and 33%: the
  clean errors are the ones that look like real ambiguity, the noisy ones are scattered
- Species with a close look-alike are still harder when noisy: error rate on noisy images by
  quartile of nearest-look-alike likeness is 5.6%, 8.3%, 9.8%, 18.1%
- I cannot give a measured ceiling. The check that would give one needs a GPU: train on renders
  only, test on fresh renders at the noisiest tenth's contrast and noise. That accuracy is the
  ceiling for the render recipe, and the gap to real noisy images is the part that is not
  ambiguity

### Pose-searched matching against the 3 source masks: no gain

`fable2_match.py`, `fable2_blend.py`: 300 images from the noisiest tenth plus 300 random
held-out images; ensemble top-10 as candidates; each candidate's 3 masks scored by normalized
correlation over 2 flips x 17 rotations (-48 to 48 degrees) x 11 sizes x every shift, with the
template norm taken inside the image window so cropped silhouettes score correctly.

| set | ensemble | matcher alone | ensemble errors fixed | correct ones broken | best blend, cross-checked |
|---|---|---|---|---|---|
| noisiest tenth | 88.7% | 57.0% | 8 of 24 | 103 of 266 | 88.7% |
| random | 93.3% | 68.7% | 5 of 15 | 79 of 280 | 93.3% |

The true id's correlation is barely above the best wrong candidate's (median 0.587 against
0.565 on noisy images, 0.740 against 0.711 on random ones). Global correlation is dominated by
blob shape; the detail that separates species is a small share of it. This agrees with the 62%
from the earlier re-ranker and my 59.6% with data-built templates. Three independent tries say
the same thing: do not build the hand-made likelihood matcher.

### Renderer against real images

`fable2_render.py`: 6,000 `render_silhouettes()` images against 6,000 real ones, median and
(1st to 99th percentile).

| statistic | real | render |
|---|---|---|
| pixels exactly 0, per image | 0 (0 to 7) | 12 (4 to 76) |
| pixels exactly 255, per image | 13 (0 to 110) | 36 (2 to 270) |
| background level | 214 (191 to 237) | 219 (175 to 255) |
| noise measure | 19.8 (8.8 to 27.1) | 22.1 (11.2 to 33.3) |
| contrast | 115 (66 to 166) | 127 (52 to 209) |
| silhouette area, edge sharpness | 0.32, 0.21 | 0.31, 0.21 |

Shape statistics match. The render's black specks do not exist in the real data (the real
median image has none), white pixels are about 3x too common, and background, contrast and noise
ranges are wider than real. 17.6% of renders fall below the real 10th percentile of
contrast/noise, so the hard regime is already over-sampled, partly with noise the real data
never shows.

### Plan changes, by expected gain per GPU-hour

1. Fix the renderer to the table above (remove the black specks, halve the white ones, background
   0.75 to 0.93, noise 0.04 to 0.14) and re-measure the render-only model (95.4% now). It is a
   minutes-long change that feeds every later run. Gain not measured
2. Run the render-on-render ceiling test at the noisiest tenth's statistics before more capacity
   runs. If that ceiling is near 99%, the remaining gap is render fidelity and training, and wider
   or deeper nets are the wrong spend
3. The one experiment for noisy images: fine-tune the best current model with the render batch
   drawn only from the real noisiest 30% range of contrast and noise, labels exact, and judge it
   by decile against the same fine-tune with the normal render batch. Stop if the three noisiest
   deciles do not gain 1 point. Gain not measured; the ceiling for any fix on the noisiest tenth
   is about +10 points there, about +1 point of overall accuracy per tenth fixed
4. Deprioritize any template or likelihood re-ranker, and more same-recipe ensemble members

## Round 3: kNN label propagation in embedding space

`fable3_embed.py`, `fable3_knn.py`. Model `cls_s51_split_r4split.pt`, penultimate layer, mean of
the image and its mirror. Embedded on CPU: the 15,541 held-out images plus a random 90,000 of
the other 374,059 images (24%), so each image has about a quarter of its possible neighbours.
Neighbours are the 50 most similar by cosine among all other embedded images; their labels are
never used. Grid over k (5 to 50), similarity temperature, mixing weight, a 0.9 confidence
filter on neighbours, and linear or log mixing; setting picked on one half of the held-out
images and scored on the other.

- Model alone (2 views): 95.52% top-1, 87.85% on the noisiest tenth
- With propagation, cross-checked: 95.60% and 88.36%; 75 images fixed, 62 broken. The two
  halves picked different settings (k=10 linear, k=50 log), a sign there is no real optimum
- Why: the nearest neighbour is similar (median cosine 0.897) but shares the true id only 94.2%
  of the time (93.2% over the first 10), measured on held-out neighbours. That is below the
  model's own accuracy, so a neighbour knows less about the image than the image does
- The gain is under the 0.5-point bar, so no pipeline function. A full pool would give about 4x
  the neighbours, but the limit here is neighbour purity, not neighbour count

## Round 4: matched-degradation fine-tune (GPU)

`fable4_ft.py`. Start: `cls_s51_split_r4split.pt`. 4,000 updates of 512 images: 384 ordinary
(labeled plus `pseudo_r4.npz`, held-out images excluded) and 128 from the cleanest 30% of train
images. Arm `deg` degrades those 128 after `augment()` to the background, contrast and noise of a
random image from the noisiest 30%; arm `plain` leaves them as they are. SGD nesterov 0.9, weight
decay 5e-4, cosine 0.01 to 0.0003, EMA 0.999 with batch-norm buffers, `augment(x, 30, 0.08,
False, False)`. No renders, no mask head. Held-out top-1 with the small TTA.

| model | top-1 | three noisiest deciles | fixed / broke |
|---|---|---|---|
| start | 95.97% | 89.6, 91.1, 93.4 | |
| `deg` | 95.99% | 90.1, 91.1, 93.1 | 67 / 64 |
| `plain` | 95.95% | 90.5, 90.5, 93.2 | 43 / 47 |

Mean of start and fine-tuned probabilities: 96.04% (`deg`), 96.00% (`plain`). No arm reached the
+0.3 bar, so no probs or weights were saved. Degradation changes 131 predictions against 90 for
the control, but as many for the worse as for the better. Together with the old `NOISE` sweep and
the CPU pilot this is three results against training on degraded real images: the model already
handles the degradation it can be taught from these images, and the remaining noisy-image errors
need information it does not have, not more noise exposure.

## Round 5: pair-posterior stage

`fable5_pair.py` (variants), `fable5_soft.py` (drop-in function, checked). Proxy: 3-model mean
probs sharpened by 2, `T_split_hc.npy`, pool = 8,000 val rows + 80,000 test rows + 79,200
unlabeled train rows (those weighted by their observed score). Score on the 8,000 val rows.

| variant | RMSE | score | pair accuracy |
|---|---|---|---|
| no reservation, unlabeled rows unused | 1.2535 | 71.40 | |
| reference: hard 0.97, unlabeled rows claim at 0.5 | 1.1006 | 74.89 | 94.80% |
| hard 0.97 for every row, 1 / 2 / 3 rounds | 1.0983 / 1.0934 / 1.0950 | 74.94 / 75.05 / 75.02 | 94.88% |
| hard 0.90 (unlabeled 0.5), 3 rounds | 1.1076 | 74.73 | 94.86% |
| hard 0.70, hard 0.50 | 1.176, 1.219 | 73.17, 72.20 | |
| soft, 1 / 2 / 3 / 4 rounds | 1.0797 / 1.0776 / 1.0769 / 1.0779 | 75.37 / 75.41 / 75.43 / 75.41 | 95.08% |
| soft with damping 0.5, 6 rounds | 1.0774 | 75.42 | 95.09% |

- Soft reservation is +0.53 points over the reference; iterating hard reservation is +0.05 to
  +0.16. Soft converges in 2 to 3 rounds and needs no damping or threshold
- Score sigma for unlabeled rows barely matters: hard gives 74.87 to 74.97 over sigma 0.5, 0.3,
  0.22, 0.15; soft gives 75.42, 75.39, 75.37, 75.32. Keep 1.0 or 0.5
- Sharpening: 2 stays best (soft: 75.38 at 1.5, 74.93 at 3; hard: 74.25 at 1.5, 73.94 at 3)
- Top-k 10 loses 0.5 point against 20 (soft 74.90). Top-k 32 ran out of memory on the 8 GB GPU:
  not measured

## Round 6: do errors concentrate on species?

`fable6_species.py` (GPU; `cls_s51_split_r4split.pt`, small TTA, 15,541 held-out images, 626
errors, 4 to 30 images per species). Writes `hard_weights.npy`.

- Mildly concentrated. The worst 5% / 10% / 20% of species hold 31% / 47% / 69% of errors; with
  one error rate for every species, chance alone gives 21% / 37% / 58%. Species with 5 or more
  errors: 9, against 0.5 expected by chance; with 3 or more: 47 against 24
- Per-species difficulty is real but noisy: split-half correlation of the per-species soft error
  (1 - probability of the true id) is 0.39, so the full estimate has reliability 0.56
- Repeating confusions are few: 576 distinct pairs for 626 errors; 20 pairs repeat and cover 11%.
  The top ones are round or near-identical species: dex 577/101 (12), 963/964 (10), 841/842 (7),
  100/577 (4), 830/101 (4), 100/101 (3)
- Traits (Spearman with species error; error rate by quartile, low to high): compactness of the
  mask +0.38 (2.0%, 2.9%, 4.0%, 7.1%); likeness to the nearest other species +0.35 (2.3% to
  6.7%); silhouette area +0.30 (2.9% to 6.5%); disagreement among a species' own 3 sources: no
  effect (+0.07). Hard species are big round blobs with a look-alike, not small or many-posed ones
- The 8 species whose mapping is not trusted have 16.8% error against 3.9% for the rest. They
  get no renders at all today (`classify.py SYNTH` keeps trusted dex only)
- `hard_weights.npy`: (3075,) weight per `masks.npz` row, proportional to the species' soft error
  shrunk toward the mean by the 0.56 reliability and floored at half the mean; sums to 1.
  Max/min ratio 8.1. The 102 hardest species (10%) get 20.0% of renders, the hardest 20% get 34.3%

## Round 7: leak hunt, the real sources, and a renderer fitted to the real images

### Leaks: none found

`fable7_leak.py`, `fable7_names.py`.

- No shared noise pattern: mean correlation of noise residuals is 0.000 for two images of a row,
  of a species, with adjacent index, and for random pairs alike
- The two images of a row share no parameter (background, silhouette level, noise, position:
  all correlations under 0.02), in train and in test rows
- The id sets only shape: share of variance explained by id is 0.46 for silhouette area and 0.24
  for radius, and 0.03 to 0.08 (chance is 0.026) for background, silhouette level, noise, speck
  counts, shading and PNG size
- Object size does not follow real height or weight (Spearman -0.04 and -0.06 after removing
  mask area)
- No fixed total degree per id: train and test degree correlate -0.17, total spread 20.1
- Test row order carries nothing; filenames are not md5/sha of the file, of the pixels, of
  integers below 3 million, or of simple id/row strings
- No pixel-space twins: a held-out image's nearest training image has the right id 11.7% of the
  time; its best same-id match (0.79) is worse than its best other-id match (0.85)
- The public repo has two commits; the deleted files are a README and attribution notices

### Front sprites are not a source

`fable7_probe.py`, `fable7_source.py`, `fable7_gap.py`, `fable7_synth.py`.

- A model trained on real images only (`cls_s0_split.pt`) classifies fresh renders by folder:
  official art 88.5%, HOME 87.9%, front sprites 52.5%, `v_bw` 51.3%, `v_back` 41.2%,
  `v_showdown` 30.1%, `v_xy` 31.2%
- `cls_s51_split_r4split.pt`, trained on renders of all three, still gets 58.5% on front-sprite
  renders against 90.2% and 90.4%
- Fitting the true species' masks to 400 clean held-out images: art or HOME is the best fit for
  89% (median correlation 0.88); front sprites win 11%, only where nothing fits well (0.80)
- Render-only A/B (width 1.0, 12,000 steps of 128, old renderer): art + HOME 55.5% on real
  held-out images, all three 54.5%
- The attribution's 3,172 silhouettes = 3 x 1,025 + 97. PokeAPI `other/home/female` has 102
  base-species files. Inference, not verified: art, HOME, a shiny variant with the same outline,
  and the HOME female forms

### What the real images contain, and the fitted renderer

`fable7_render.py` (drop-in `render_silhouettes`, settings in `CFG`), checks in `fable7_check.py`,
`fable7_noise.py`, `fable7_specks.py`, `fable7_hist.py`, `fable7_holes.py`, `fable7_pose.py`.

- Specks are exact values: dark = gray 25, bright = gray 245. Mean 8.1 and 10.3 pixels per
  image (neighbouring gray values 0.4 and 2.7), counts 2 to 17 per image, correlated 0.43. My
  round 2 advice to drop dark specks was wrong: I counted pixels equal to 0
- Occlusion is a small light rectangle. Interior holes of 12+ px appear in 6.0% of clean real
  images, 3 to 9 px a side, median 6 x 6; renders without occlusion show 2.0% (natural holes).
  The old box (half-size 3 to 11 anywhere) is what made renders hard: `cls_s51` scores 88.5% on
  old renders and 99.2% with occlusion off
- Geometry from fitting true masks to 400 clean real images: rotation 1st/99th percentile +-55
  (7.9% beyond +-45); size quantiles 0.65 / 0.90 / 1.35 at 1% / 50% / 99%; shift +-7 px; 12% of
  images have under 90% of the silhouette in frame
- Noise: robust sd 15.9 / 23.9 / 30.2 gray levels by tercile, neighbour correlation -0.025 (no
  blur after noise); silhouette level rises from 78 to 97 as noise grows; background 207 to 210
- With occlusion off, `cls_s51` scores 94 to 99% on renders in the four noisiest deciles, where
  real images score 89 to 94%. Noise alone is not what makes noisy real images hard

Check, `cls_s51` top-1 by real contrast/noise decile, noisiest first:

| images | deciles | all |
|---|---|---|
| real held-out | 89.2 90.4 93.4 94.4 96.4 97.0 99.4 98.8 99.8 99.4 | 95.8 |
| fitted renderer, `masks2.npz` | 80.2 88.9 96.5 94.2 96.4 97.8 99.0 98.3 99.4 99.1 | 95.5 |
| old renderer, art + HOME | 52.7 73.9 77.7 89.4 90.5 87.4 92.7 92.4 91.3 91.9 | 88.5 |

Open: the noisiest decile is still harder in renders (80 against 89), and the occlusion rate
(40%) was set by matching accuracy by decile, since hole counts barely move with it. No model
has been trained with the fitted renderer in these notes unless a line below says so.

## Round 8: does the fitted renderer matter, and a second pass

- Render-only control (`fable7_synth.py`, width 1.0, 12,000 steps of 128 renders, art + HOME
  masks, scored on real held-out images): old renderer 55.5%, first fit (`fable7_render.py`)
  73.1%, second fit (`fable9_render.py`) 74.3%. One seed each
- Render pretraining loses to mixed batches at equal budget (`fable8_pre.py`, width 1.0, 24,000
  steps of 128): mixed 91.8%, renders for 16,000 steps then mixed for 8,000 gives 88.6%. During
  the render-only phase accuracy on real images fell from 60.4% to 53.7% while render loss kept
  falling, so render-only training overfits the remaining gap
- Second pass, each change from a measurement (`fable8_disc.py`, `fable8_shade.py`,
  `fable9_ks.py`, `fable9_check.py`):
  - shading: real background slope is 11.8 gray levels across the frame at the median (first fit
    gave 20) and the silhouette shares it -> 0.14, added to the whole image
  - edges: render at 64 px and average down, then Gaussian blur sigma 0.4 to 0.75 on every image
    (box blur on half of them was too sharp or too flat)
  - contrast: real contrast is narrower than independent levels give (86 to 152 at the 5th and
    95th percentile) -> silhouette = background - U(0.335, 0.61), plus 0.06 x noise level
  - position and size: shift 0.42, size 0.72 to 1.15 with 8% up to 1.4
  - noise 0.038 to 0.143, skewed high (level ** 0.7)
- A small net tells renders from real images with accuracy 94.6% (first fit), 90.3% (shading),
  79.9% (edges and blur), 73.8% (all of the above). Without specks it is 99.8%
- After the second pass the largest KS distance over 22 per-image statistics is 0.076
- `cls_s51` by decile on second-fit renders, noisiest first: 89.5 94.1 95.8 97.8 98.4 98.2 98.4
  99.0 99.6 99.5 (real: 89.2 90.4 93.4 94.4 96.4 97.0 99.4 98.8 99.8 99.4). The noisiest decile
  now matches; deciles 2 to 5 are 3 to 4 points easier in renders than real
