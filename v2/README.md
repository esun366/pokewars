# v2 pipeline

Predicts battle scores in two parts: a CNN names the anonymous identity in each image, and a
matchup model predicts the score for every pair of identities. Run everything from the folder
that holds `data/` (the course repo clone), `ext/` (PokeAPI CSVs and sprites) and these files.
`run.sh` runs a script with torch on NixOS; elsewhere, use plain `python`.

## Findings that shape the design

- Every labeled row has `pokemon_id1 < pokemon_id2`, and no pair repeats, so test pairs are new
  pairs that also satisfy `id1 < id2`.
- Every score is exactly `10 * wins / 2048`: the win rate of simulated battles.
- A per-id strength model is useless (RMSE 3.6). An antisymmetric bilinear logit fit with
  binary cross-entropy on `score / 10` gets RMSE 0.80 with true identities.
- 1,025 identities are the real Pokemon species, so real types and stats can be used once ids
  are mapped to Pokedex numbers (allowed per the course Ed answer, if described in the form).

## Steps

```sh
./run.sh src/prep.py                        # cache every image into cache.npz
./run.sh src/make_split.py                  # local test: 8,000 labeled rows, images held out
./run.sh src/classify.py 30 0 split.npz     # identity CNN -> probs_s0_split.npz
./run.sh src/matchup.py T_split.npy --val --split split.npz --seeds 1
./run.sh src/pipeline.py evaluate probs_s0_split.npz T_split.npy   # local test RMSE
./run.sh src/synth.py 20000                 # map anonymous ids to dex numbers -> mapping.npz
./run.sh src/fit_real.py                    # how much real types and stats explain
```

For the submission, train on everything (`classify.py 30 0 0`, `matchup.py T.npy`), then
`pipeline.py pseudo` and `pipeline.py submit`.

`hc/` holds a [hillclimb](https://github.com/rebase-energy/hillclimb) problem that searches
for a better matchup model against hidden pairs.
