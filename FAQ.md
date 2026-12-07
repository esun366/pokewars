# FAQ

Answers to the questions that came up while building the submission. Numbers come from
`EXPERIMENTS.md` (local test: 8,000 held-out labeled battles) and `SUBMISSIONS.md` (Kaggle scores).

## Results

**What is the final score?**
v18, built entirely from this repo's code: Kaggle public 84.82 (local 86.59). The other selected
submission is v17, 84.24. Raichu (the extra-credit benchmark) is 81.46.

**Will it hold on the private leaderboard (the other 70% of the test set)?**
Very likely. With about 56,000 private rows, a score typically moves by about +-0.25 between the
public and private boards (estimated from the bootstrap spread of our local test, not measured on
the private split). v18 is 3.4 points above Raichu.

**Why did the local score and the Kaggle score disagree for v18?**
v18 was 0.43 below v17 locally but 0.58 above it on Kaggle. Its models trained on round-9 pseudo
labels, which include labels for the test images themselves (from the 98.5%-pair-accuracy v14s
ensemble). The local test images were never pseudo-labeled, so the local score cannot see that gain.

**Why is the local score 1.5 to 3 points above Kaggle?**
Every choice tuned on the same 8,000 local rows (sharpening, view set, ensemble members) fits their
noise a little. The gap grew from 1.45 (v10) to 2.9 (v14s); v18's 1.77 is smaller for the round-9
reason above. Later decisions were tuned on one half of the rows and confirmed on the other.

**Are we overfitting?**
Not in the sense that matters. The models never see the local test images or the Kaggle test
labels. The local score is optimistic for the reason above, but Kaggle scores were never tuned
against: only a few submissions were made, each chosen by local score first.

## Method

**What does the pipeline do?** Two steps:
1. Identify each Pokemon: ResNet and ConvNeXt classifiers over the 1,025 anonymous ids, about 98%
   right per image.
2. Predict the battle: a matchup model gives the score for any pair of species (error 0.19 out of
   10 with the right pair). Each battle's prediction is the average over its likely pairs,
   enforcing the dataset's rules ("soft pair reservation").

**What is soft pair reservation?**
Every pair of species appears once across train and test, and the first id is always smaller.
So a pair one row claims confidently is unlikely for every other row: each row's pair weights are
multiplied by the chance no other row owns the pair, for 3 rounds. It beats forbidding claimed
pairs outright by 0.3.

**Which error matters more, recognition or matchup?**
Recognition. About 1.5% of battles get the wrong pair, and those rows carry about 74% of the
squared error. The matchup error on correct pairs is most of the rest.

**What external data did we use?**
Only PokeAPI's public GitHub repositories, no pretrained models:
- sprites (official artwork and HOME renders, including alternate forms): to map the anonymous ids
  to species, and as silhouettes for synthetic training images
- data tables (stats, types, moves, learnsets, abilities): matchup model features

**How did we know the images came from PokeAPI?**
The organizers' attribution files, deleted from the course repo but still in its git history, say
the silhouettes were "derived from the original Pokemon artwork collected by PokeAPI contributors".

**What were the biggest improvements?** (`KEY_INSIGHTS.md` has the details)
1. Rendering synthetic images from every PokeAPI source, including alternate forms.
2. A renderer with three difficulty levels where rotation, blur, contrast and occlusion get harder
   together: single model 96.6% -> 97.6%.
3. ConvNeXt trained with AdamW (no decay on its layer scales): 98.1%, our best single model.
4. "near16" test-time views: +1.2.
5. Dropping weaker legacy models from the ensemble: +1.1, then more ConvNeXt seeds.

**Did the teammates' exact-only fine-tune help?**
No: it lowered our best accuracy from 97.65% to 97.51%. It helped their models, which trained with
heavy interpolated rotations; ours train on renders that copy the real blur.

**What did not help?** See the "did not help" tables in `EXPERIMENTS.md`: textured sprite renders,
template matching, a generative re-ranker, a higher blur cap, special handling of near-duplicate
silhouettes, weighting the ConvNeXt higher, shrinking predictions toward 5, and more.

## Models

**How many models are in the final submission?**
10: 1 level-renderer ResNet pair and 4 ConvNeXt pairs. Each pair is one run trained without the
local test battles (so it can be scored) and one trained on all labeled data. Dropping the split
twins cost 0.39 on Kaggle (v16f), so both stay.

**How many parameters?**
ResNet (2x wide, 3 blocks per stage): 70.8M. ConvNeXt (width 1.5): 19.8M. The matchup model: about
5M over 3 seeds. The 10-model ensemble is about 300M (2 x 70.8M + 8 x 19.8M).

**Is that too many?**
The ResNet is large for 32x32 images (most of its parameters sit in the 4x4 last stage), but it
trains on about 370,000 real and pseudo-labeled images plus unlimited renders, so it does not
memorize. The ConvNeXt is more accurate at a quarter of the size.

## Code

**How big is the code, and how was it checked?**
13 modules in `src/pokewars`, about 1,350 lines by tokei (docstrings included). It was reviewed by
Codex twice and by an audit (six area auditors, an architecture review, a simplification pass and
an overkill pass). CI runs `ruff format --check`, `ruff check` and 23 pytest tests. Against the
original scripts, the cleaned code reproduces v16's local score (86.26) from its saved predictions;
`README.md` lists the deliberate changes. `tests/golden.py` showed every later refactor left
training and prediction outputs bit-identical, and the final models were retrained with the
cleaned code.

**Can I reproduce the submission?** `README.md` gives the commands; `MODELS.md` lists the runs.
Runs are close to, not bit-for-bit equal to, the submitted ones (cuDNN autotuning).

## Compute

**How much compute?**
About 100 GPU-hours on rented RTX 5090s (Vast.ai, $68 in total) plus about 25 to 30 hours on a
local RTX 3070. A final ConvNeXt (40 epochs) takes about 45 minutes on a 5090; the ResNet (80
epochs) about 2.2 hours.
