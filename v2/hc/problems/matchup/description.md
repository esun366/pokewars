# Pokemon battle matchup table

Predict the battle score between two Pokemon from their anonymous identities.

## Data (`data_dir`)

- `pairs.npz`: arrays `a`, `b` (int ids in 1..1025) and `y` (float score in [0, 10]) for
  164,800 observed battles. Higher `y` favours `a`, lower favours `b`, 5 is even.

Facts measured on this data:

- `a < b` in every row, and each pair appears at most once. Scored pairs are new pairs,
  also with `a < b`, never in `pairs.npz`.
- Scores are bimodal: about a quarter are below 0.08 and a quarter above 9.92.
- The 1,025 ids are the real Pokemon species (anonymised, not Pokedex order); battles likely
  follow type matchups and stats, so the score is matchup-specific, not one strength per id.
- A strength-only Bradley-Terry model is useless (rmse 3.6). An antisymmetric logit
  `s_a - s_b + u_a.v_b - u_b.v_a` (rank 16) fit with binary cross-entropy on `y/10` gets
  about 0.82 (the baseline). MSE through the sigmoid did worse (0.98); dropping antisymmetry
  did much worse (1.7). Averaging seeds of the baseline changes nothing.

## Scoring

RMSE between `clip(T[a, b], 0, 10)` and the true score on 20,000 held-out pairs. Lower is
better. The leaderboard's best teams reach about 0.42 end to end.

## The generator

Every `y` is exactly `10 * wins / 2048` (2,049 distinct values, no exceptions), so each score is
the win rate of 2,048 simulated battles, very likely using real Pokemon types and base stats.
BCE on `y/10` is the binomial likelihood of those wins. The sampling noise floor is about 0.05
rmse, so the 0.82 baseline is far from what the data allows. Even win counts dominate (2046,
2, 2044, 4 are the most common after 0 and 2048).
