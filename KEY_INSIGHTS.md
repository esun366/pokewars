# Pokewars: everything we learned

The master document: results, how the data works, every technique with its settings, what did not
help, and general lessons. Numbers are local-test scores (8,000 held-out labeled battles) unless
marked Kaggle. Images are 32x32 grayscale; gray levels are on a 0-255 scale.

## Results

| Build | Kaggle public | What changed |
|---|---|---|
| first team submission | 60.85 | |
| 3-CNN ensemble + matchup model | 69.71 | |
| 30-model ensemble + pair reservation + synthetic renders | 78.70 | |
| level renderer + 16-view test-time augmentation | 81.37 | |
| drop 6 weak legacy models | 82.02 | crossed Raichu (81.46) |
| + ConvNeXt with AdamW (8 models) | 83.47 | |
| simplified to 1 ResNet pair + 1 ConvNeXt pair | 83.41 | |
| + a bigger ConvNeXt pair, refitted matchup table | 84.24 | |
| **retrained from clean code: 1 ResNet + 4 ConvNeXt pairs, newest pseudo labels** | **84.82** | final |

The pipeline in one line: identify both Pokemon in each battle (about 98% per image), predict the
score for every possible pair (0.19 error with true identities), and average each battle's score over
its likely pairs under the dataset's pairing rules.

## 0. How the data works (read this first)

- **The anonymous ids are the real species.** The 1,025 ids map one-to-one to Pokedex numbers: train
  a classifier on rendered PokeAPI sprites, score every labeled image, then solve an assignment
  problem (each Pokedex number used once). An independent template-matching method agreed on all 649
  ids where both were confident. This unlocks real stats, types and movesets for the matchup model.
- **Hidden rules** (hold on every labeled row):
  - the first id is always smaller than the second
  - each pair of species appears at most once across train and test
  - every test image appears in exactly one test row
  - scores are exactly 10 x wins / 2048
- **Where the error is.** About 1.5% of battles get the wrong pair, and they carry about 75% of the
  squared error; the matchup model is not the bottleneck. Wrong images are 92% hard-level (blur above
  1 px in half of them, rotation above 60 degrees in half). About 10% of the error is near-identical
  silhouettes (for example Voltorb, Electrode and Solosis), which no setting fixed.

## 1. The source images are PokeAPI official artwork plus HOME renders, including alternate forms

- The organizers' attribution files (deleted from the course's GitHub repo but still in its history)
  say the images are silhouettes "derived from the original Pokemon artwork collected by PokeAPI
  contributors", extracted by alpha mask, then augmented.
- Use every official-artwork and HOME image, including female and alternate forms (megas, regional
  forms, gmax): 2,785 silhouettes. Named variants such as Unown letters are not sources.
- Each species gets an equal share of renders, however many source images it has.
- The species with alternate forms caused 31% of our errors before we added the missing forms.

## 2. A renderer with three difficulty levels for synthetic training images

Real images come in difficulty levels where rotation, blur, low contrast, shift, size and
occlusion all get harder together, not independently. Each rendered image first draws a level,
then draws every setting uniformly from that level's range:

| Setting | Easy | Medium | Hard |
|---|---|---|---|
| share of images | 11% | 34% | 55% |
| rotation, uniform within +- | 30 deg | 57 deg | 90 deg |
| object size (relative to frame) | 0.70-1.02 | 0.74-1.15 | 0.76-1.24 |
| shift (fraction of half-frame) | 0.33 | 0.50 | 0.60 |
| gaussian blur sigma (px) | 0.25-0.47 | 0.30-0.75 | 0.40-1.10 |
| pixel noise sd (gray levels) | 9.5-16 | 16-25 | 25-37 |
| contrast, background minus silhouette | 118-162 | 92-150 | 72-125 |
| specks per image (40% dark at 25, 60% bright at 245) | 2-11 | 7-22 | 15-32 |
| occlusion chance | 40% | 55% | 55% |
| occlusion box half-size (px) | 1.5-2.6 | 1.5-4.0 | 1.5-4.5 |

Settings shared by all levels:
- random horizontal flip
- aspect stretch up to +-7.5% (log scale)
- shifts biased toward the centre: |u|^1.6 with u uniform in -1..1
- background 186-221 gray, plus a linear gradient of up to +-19 across the frame
- occlusion: a background-colored rectangle centred on a random silhouette pixel
- render at 64x64, then average down to 32x32 before the blur and noise

Effect: a single ResNet went from 96.6% to 97.4% per image; per-level occlusion took it to 97.6%.
Training batches mix real and rendered images one to one.

## 3. ConvNeXt with AdamW

- A ConvNeXt-style network failed with our SGD recipe (1% at epoch 5) and looked like a dead end.
- With AdamW and no weight decay on its layer scales, it reaches 98.1% per image alone, our best
  single model. Alone it scores 84.69, above our earlier 5-model ensemble.
- Network (width 1.5):
  - stem: a 3x3 convolution at stride 1 (no downsampling, since images are only 32x32)
  - 4 stages of 96 / 192 / 384 / 768 channels with 2 / 2 / 6 / 2 blocks
  - between stages, a 2x2 stride-2 convolution
  - each block: depthwise 7x7 convolution, batch norm, 1x1 to 4x channels, GELU, 1x1 back, then a
    per-channel layer scale starting at 1e-6, plus the residual
  - head: global average pool, batch norm, dropout 0.2, linear layer over 1,025 classes
- Training: AdamW at lr 0.002 with weight decay 0.05 on convolution and linear weights only (none on
  biases, norms or layer scales), batch 256, 40 epochs, one-cycle schedule (15% warm-up), weight
  averaging (EMA) at 0.999, no label smoothing.
- Augmentation: rotation within +-25 deg, zoom +-8%, flips.

The ResNet it is ensembled with:
- 2x width (128 / 256 / 512 / 1024 channels), 3 residual blocks per stage, 3x3 stride-1 stem
- SGD with Nesterov momentum 0.9, lr 0.2, weight decay 5e-4, batch 512, 80 epochs
- one-cycle schedule, EMA 0.999, no label smoothing, dropout 0.2
- augmentation: rotation within +-30 deg, zoom +-8%, flips

Both train on the labeled images plus pseudo labels (below) plus the renders.

## 4. 16-view test-time augmentation

- Classify each image 16 times and average the probabilities. The 16 views are the image and its
  mirror, each in 8 versions:
  - unchanged
  - rotated +10 and -10 deg
  - zoomed out to 0.9
  - gaussian blur, sigma 0.6 px
  - contrast scaled by 0.8 around the image's median
  - rotated +15 and -15 deg with zoom 0.9
- +0.3 to +0.6 per-image accuracy per model, +1.2 local on a 7-model ensemble. Wider rotations
  (+-45 to +-90) hurt.

## 5. Soft pair reservation

- Each pair of species appears only once across train and test, and the first id is always smaller.
- Steps:
  1. Average the models' probabilities, then sharpen by squaring and renormalizing (power 2).
  2. Keep each image's top 20 candidate species.
  3. For every row, weigh each candidate pair by the product of its two images' probabilities. Drop
     pairs with first id >= second id, and pairs already seen in labeled training.
  4. For unlabeled training rows, also weight each pair by how well it explains the row's known
     score: exp(-(T[a,b] - y)^2 / 2), where T is the matchup table.
  5. Multiply each pair's weight by the chance that no other row owns it, the product over all other
     rows of (1 - their weight on that pair). Renormalize, and repeat 3 rounds.
  6. The prediction is each row's weighted average of T[a,b].
- This beats hard reservation (forbid claimed pairs) by 0.3. 98.5% of battles get the right pair
  (98.7% with the final ensemble).

## 6. The matchup model (pair of species -> score)

- Its error is 0.19 out of 10 with true identities (0.22 before refitting it on pairs inferred by
  stronger classifiers). Training is on the labeled pairs, plus pairs inferred for unlabeled rows
  at half weight.
- The model is antisymmetric, so swapping the two Pokemon flips the result:
  logit(a, b) = g(a, b) - g(b, a) + s_a - s_b + U_a.V_b - U_b.V_a
  - g: an MLP (hidden 1024, 1024, 512) over both Pokemon's encodings and directional pair features
  - s: a free strength per species
  - U, V: rank-16 embeddings
- Per-Pokemon features from PokeAPI:
  - base stats, types, abilities, and a learnset type and power profile
  - encoded to 32 numbers, plus a free per-species embedding
- Pair features: a level-50 damage model, covering:
  - each side's best move per damage class, with type effectiveness, same-type bonus and accuracy
  - fraction of HP per hit, hits to knock out, priority hits, speed order
- Training: binary cross-entropy on score/10, AdamW at lr 0.002, 100 epochs; final model averages 3
  seeds.

## 7. Pseudo labels

- Label unlabeled training images and test images with the ensemble's own predictions, keeping only
  those at probability 0.95 or above, then retrain on them. That's about 225,000 images.
- Test images take their label from the soft-reservation pair posterior, not from the image alone,
  because the row's pair constraint adds information.
- Unlabeled training images multiply their evidence across every battle they appear in, weighting
  candidate pairs by how well the matchup table fits each battle's observed score.
- Pseudo labels on the test images help more than the local score shows. The local test images are
  never pseudo-labeled, so the gain only appears on Kaggle: the final ensemble, trained on round-9
  labels that cover the test images, scored 0.43 below the previous best locally but 0.58 above it
  on Kaggle.

## 8. A small ensemble of strong models beats a big ensemble of mixed ones

- With equal weights, a weaker model gets the same vote as a strong one. Once the level-renderer
  models reached 97.4-97.6%, the older 93-96% models added more wrong votes than useful diversity.
- Dropping 6 legacy models: 83.13 -> 84.26 local (Kaggle 81.37 -> 82.02).
- 3 ResNet pairs + 1 ConvNeXt pair: 86.39 local, 83.47 Kaggle. 1 ResNet pair + 1 ConvNeXt pair:
  86.26 local. Two recipes that make different mistakes beat many of one kind.
- More ConvNeXts still help: on top of 1 ResNet + 1 ConvNeXt, one more ConvNeXt (same recipe, 60
  epochs) raised the split-model score from 86.46 to 86.98, and two extra ConvNeXts (one at width
  2.0) to 87.25, on both halves of the local test.
- Final submission: 1 ResNet pair + 4 ConvNeXt pairs (10 models) on round-9 pseudo labels, 86.59
  local, 84.82 Kaggle, our best. The previous best, 1 ResNet pair + 2 ConvNeXt pairs on older
  labels, scored 87.02 local and 84.24 Kaggle. The Raichu benchmark is 81.46.
- Each "pair" is one model trained without the local-test battles (to score it) and one trained on
  all labeled data; the submission averages both. Using only the full-data models cost 0.39 on
  Kaggle, so both stay.
- Keep equal weights. Weighting the ConvNeXt higher lowered the score on both halves: it is
  overconfident when wrong.

## 9. Validation: trust it, but not too much

- Hold out battles whose images no model trains on (8,000 rows here); score every change on it.
- Every choice tuned on the same rows fits their noise: the local score drifted from 1.45 to about 3
  points above Kaggle. Decide on one half of the rows and confirm on the other.
- Judge changes by the end score, not by per-image accuracy: a test-time view set with the same
  accuracy scored 0.4 lower end to end.
- Submit chosen candidates to Kaggle rather than probing it with many variants.

## 10. What did not help

| Idea | Result |
|---|---|
| classifiers trained on textured sprite renders | 86-88%, far below silhouette renders |
| template matching or prototype matching against artwork | hurt |
| a generative re-ranker fitting the top-5 candidates' silhouettes | 76% vs 90% for the classifier |
| pretraining on renders only, then fine-tuning on real images | 88.6% vs 91.8% for mixed batches |
| wide-rotation or 90-degree-turn test-time views | lose to the 16 gentle views |
| fine-tuning with exact transforms only (flips and 90-degree turns) | 97.51% vs 97.65% |
| a higher blur ceiling for the hard level (1.4 px) | 97.61% vs 97.74% |
| dropping or re-trusting near-duplicate species in the renders | no change |
| weighting the ConvNeXt higher; sharpening above power 2; fewer or more candidates | flat or worse |
| shrinking predictions toward 5 | fitted scale 0.997: no effect |
| literal battle simulators for the matchup | 3.25 error at best vs 0.19 |
| stochastic depth in the ConvNeXt | +0.14 per image, not worth retraining for |

## 11. General lessons

1. **Learn how the data was made before tuning models.** Reproducing the generator (sources and
   degradation levels) beat every modelling trick.
2. **Measure where the error comes from first.** Recognition, not scoring, held 75% of it.
3. **Use the structure in the data.** Pairing rules, fixed counts and orderings are free information.
4. **Prune ensembles.** With equal weights a weak model votes like a strong one; re-check membership
   whenever a clearly stronger model arrives.
5. **Prefer diversity to repetition**, but extra seeds of the strongest family still pay.
6. **Re-test dead ends when the setup changes.** ConvNeXt "failed" only because of its optimizer.
7. **Pseudo-label the test data** if the rules allow; the gain may be invisible locally.
8. **Keep the code clean enough to retrain from scratch.** The best result came from a full retrain
   with the cleaned code.
