# Battle simulator notes

Code: `src/sim_battle.py` (simulator), `src/sim_marg.py` (label-histogram match, no mapping
needed), `src/sim_eval.py` (RMSE vs train through `mapping.npz`), `src/sim_mapcheck.py`
(mapping strength), `src/sim_explore.py` (label stats).

Variant keys and defaults are in `DEFAULT` in `src/sim_battle.py`. `{}` means the default:
level 50, base stats, power 80, STAB 1.5, category by higher attack stat, best own type vs the
defender, roll U(0.85, 1.00), no crits, no misses, random speed ties, draw after 48 attacks each.

## Label facts

- 264,000 rows, 70% with anon ids; 184,800 labeled pairs, all distinct (no repeats, so no
  direct noise floor from duplicates)
- win count w = result * 204.8; odd w in 8.5% of rows (12.9% of interior rows), so outcomes
  look like 1024 battles counted twice, with odd counts from draws or similar
- histogram of w over bins [0], [1,32), [32,256), [256,1024), [1024,1792), [1792,2016),
  [2016,2047), [2047], [2048]:
  0.169 0.106 0.108 0.117 0.118 0.104 0.109 0.001 0.169
- per-anon-id mean score (as first, 10 - result as second) ranges 0.30 to 8.68

## Marginal match (random dex pairs, no mapping)

L1 distance between a variant's binomial(2048, p) histogram and the label histogram, and the
fraction at exactly 0 or 2048 (labels: 0.338). From `sim_marg.log`.

| variant | L1 | frac 0/2048 |
|---|---|---|
| {} | 1.161 | 0.917 |
| crit 1/24 | 0.876 | 0.775 |
| acc 0.9 | 0.503 | 0.183 |
| acc 0.9, crit 1/24 | 0.511 | 0.170 |
| acc 0.8 | 0.522 | 0.112 |
| acc 0.7 | 0.582 | 0.081 |
| level 100 | 1.209 | 0.942 |
| level stats (IV 31, EV 0), L50 | 1.087 | 0.878 |
| level stats, L100 | 1.090 | 0.879 |
| power 40 | 1.129 | 0.901 |
| power 120 | 1.184 | 0.930 |
| move best | 1.160 | 0.917 |
| move rand_type | 0.910 | 0.793 |
| move rand_all | 0.619 | 0.601 |
| rand_all, acc 0.9, crit 1/24 | 0.314 | 0.215 |
| roll U(0.5, 1) | 0.660 | 0.662 |
| roll U(0, 1) | 0.365 | 0.167 |
| crit 0.25 x2 | 0.693 | 0.665 |

The plain simulator is far too deterministic: the labels need extra per-battle randomness
(misses, random move choice, or a wide roll).

## Per-pokemon strength spread (no mapping)

Each pokemon's mean score vs 120 random opponents (random order), sorted, against the sorted
per-anon-id mean score from train (quantiles 0/10/50/90/100%: 0.30 2.66 5.25 7.09 8.68). From
`sim_strength.log` (`src/sim_strength.py`).

| variant | mean abs gap | quantiles |
|---|---|---|
| {} | 0.690 | 0.08 1.51 5.27 8.15 9.76 |
| acc 0.9 | 0.598 | 0.16 1.66 5.31 8.00 9.60 |
| acc 0.8 | 0.508 | 0.25 1.81 5.30 7.83 9.48 |
| roll U(0, 1) | 0.536 | 0.12 1.78 5.31 7.81 9.53 |
| rand_all, acc 0.9, crit 0.0417 | 0.531 | 0.23 1.81 5.47 7.82 9.56 |
| move best | 0.705 | 0.00 1.50 5.25 8.14 9.95 |
| level stats | 0.529 | 0.00 1.74 5.25 7.93 9.58 |

The labels spread pokemon strength less than any variant, while still having 34% of pairs at
exactly 0 or 2048: real strength looks less tied to base stats than these simulators assume.

## Mapping

Trusted `mapping.npz` (written 16:37 after the synth.log "median margin" line): 1017 of 1025
ids have a unique top dex, assignment agrees with per-id argmax 0.9922, median margin 2.883.
`src/sim_mapcheck.py`: per-anon-id mean score correlates 0.934 with the mapped dex's base stat
total (shuffled-mapping null 0.019), 0.415 with speed, 0.639 with hp. The mapping is strong.

## RMSE vs train (20k random labeled rows, seed 0; `sim_eval.log`)

calib = RMSE after fitting 10 * sigmoid(a * logit(p) + b) on the same rows.
Constant prediction (mean 5.02): RMSE 4.377.

| variant | RMSE | calib |
|---|---|---|
| {} | 4.372 | 3.614 |
| acc 0.9 | 4.032 | 3.389 |
| acc 0.8 | 3.808 | 3.365 |
| crit 0.0417 | 4.313 | 3.572 |
| roll U(0, 1) | 3.580 | 3.251 |
| move best | 4.365 | 3.610 |
| level stats (IV 31, EV 0), L50 | 4.211 | 3.504 |
| level 100 | 4.842 | 3.884 |
| rand_all, acc 0.9, crit 0.0417 | 3.683 | 3.345 |
| roll U(0, 1), all 184,800 rows | 3.586 | 3.263 |

`sim_table.npy` holds the roll U(0, 1) variant (analytic), T[a, b] = 10 * p, row/col 0 zero.

## Non-simulator fits on all 184,800 rows (`src/sim_bt.py`, `src/sim_fit.py`, `sim_fit.log`)

- Bradley-Terry per-id strength: RMSE 3.636; strength vs base stats R2 0.88
- BT + free per-level type term g(ea) - g(eb), RMSE by effectiveness definition:
  max over own types 3.110, mean 3.126, product 3.208, primary type only 3.268,
  defender primary type only 3.290, min 3.305
- the learned g is not the chart: immune (0x) is about as bad as 0.25x, and 4x is only about
  twice the effect of 2x

## Conclusion

The mapping is strong, but no simulator variant or real-stat/type model gets below ~3.1, against
0.74-0.82 for a learned latent table. Real base stats and the real type chart explain only part
of the labels. The scores do not come from a standard damage-formula battle on real data.
Stopped tuning per the lead.
