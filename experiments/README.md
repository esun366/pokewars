# Experiments

One-off scripts kept as evidence for the results in `../EXPERIMENTS.md` and the notes in `notes/`.
They are not part of the pipeline and are kept as they ran: they import the old flat module names
(`predict`, `classify_net`, `sprites`, `fable10_render`, ...) from `src/` and expect to run from
the working folder with its data files. To run one, check out commit `f125a2a` (the last commit
with the flat layout) and run it from the repo root with `./run.sh src/<script>.py`.

Each script's first lines say what it measures and how to call it.

## Families

| Scripts | What they are | Notes |
|---|---|---|
| `explore*.py`, `look*.py`, `stats.py`, `count_check.py` | first looks at the data: score histograms, pair rules, image statistics | `../EXPERIMENTS.md` "How the data was made" |
| `battle_rules.py`, `real_check.py` | what drives the battle score: interpretable fits on real stats and types | `../EXPERIMENTS.md` "Matchup model" |
| `sim_*.py` | literal battle simulators and Bradley-Terry fits (RMSE 3.25 at best) | `notes/sim_notes.md` |
| `matchup.py`, `fit_real.py` | the antisymmetric bilinear matchup model (RMSE 0.52 with real features), superseded by the neural model in `src/pokewars/matchup.py` | `../EXPERIMENTS.md` |
| `map2_*.py`, `template_rerank.py` | the second, template-based id-to-Pokedex mapping (agrees with the pipeline's on all 649 ids where both are confident) and template re-ranking (hurt) | `notes/fable_notes.md` |
| `sprite_cls.py`, `pose_clusters.py`, `nn_check.py` | classifiers on textured sprites, source and pose fingerprints, near-duplicate checks | `notes/fable_notes.md` |
| `tta_eval.py`, `err_split.py`, `eval_combo.py` | test-time view sets, where the local error comes from, sharpening sweeps without reservation | `../EXPERIMENTS.md` |
| `pipeline.py`, `eval_reserve.py` | the old end-to-end driver with hard cross-row pair reservation (`RESERVE=0.97`), replaced by soft reservation (+0.3) | `../EXPERIMENTS.md` |
| `pseudo_images.py`, `joint_labels.py` | round-1 pseudo labels from pseudo-labeled pairs; round-4 labels that multiply an image's evidence across its battles | `../EXPERIMENTS.md` "Pseudo labels" |
| `fable_*.py`, `fable2_*.py` to `fable9_*.py` | analysis rounds 1 to 9: calibration, leaks, noise model, renderer fits, look-alike species, fine-tune pilots | `notes/fable_notes.md` |
| `fable10_*.py` | the level renderer's derivation: inverse rendering of real images, alternate-form sources, renderer A/B fine-tunes, ConvNeXt with AdamW | `notes/fable10_notes.md` |
| `fableB_*.py` | inference-time gains: the near16 view set (+1.2), calibration, member weights, error location | `notes/fableB_notes.md` |
| `codex_*.py` | identity signals from shape, pose and source on CPU (no gain found) | each script's docstring |
| `render_check_renders.png`, `render_check_real.png` | 64 level renders next to 64 real images, a visual check of the cleaned renderer | `../src/pokewars/render.py` |
| `fable10_render.py` | the level renderer as it ran, with the empirical renderer `render_emp` (too hard, not used) | `notes/fable10_notes.md` |
| `legacy/` | code of recipes no longer in the ensemble: the round-2, round-7 and round-8 renderers (`sprites.py`, `fable7_render.py`, `fable9_render.py`), confident-image pseudo labels (`pseudo_all.py`), the end-to-end fine-tune (`e2e.py`), and the original trainer with every legacy option (`classify.py`, `classify_net.py`: photometric augmentation `PHOTO`, `NOISE`, distillation `SOFT`, older renderers `RENDER=fit/fit2`, older view sets) | `../EXPERIMENTS.md` |

The original pipeline modules (`classify.py`, `classify_net.py`, `predict.py`, `fable5_soft.py`,
`soft_run.py`, `synth.py`, `matchup_hc_best.py`, ...) live on, refactored, in `src/pokewars/`;
`git log --follow` traces each one.
