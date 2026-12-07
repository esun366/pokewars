# Pokewar Supplement form: answers, field by field

Deadline: Dec 16, 23:59 EST. Fields marked [YOU] only you can fill or confirm.

## For teammates: what each of us submits

Every team member submits the form separately. Keep the shared answers identical, so the team's
forms agree; fill in the personal ones yourself.

| Field | Shared (copy from below) or personal |
|---|---|
| Email, full name, NetID, Kaggle account name | personal |
| Team name | shared: LavaPoke |
| Number of teammates, their NetIDs | personal (everyone except yourself) |
| Comment / peer evaluation of each teammate | personal |
| Code upload | shared: the same `pokewars_code.zip` (ask Eric for the file) |
| Method (2-3 sentences) | shared: copy the text below |
| AI and agent tools | shared: copy the text below, then add any tool you used yourself |
| Time spent | personal |
| Feedback | personal (optional) |

The selected Kaggle submissions are team-wide: sub_v18_clean.csv (84.82) and sub_v17_6models.csv
(84.24), the team's two best public scores, which Kaggle selects automatically. Do not select a
different one on Kaggle; selection is shared by the whole team.

## Field by field

**Email**: [YOU] (prefilled by the form)

**Your Full Name**: [YOU]

**Your NetID**: [YOU]

**Your Account Name in Kaggle**: [YOU] (your Kaggle username, not the display name "Eric Shen")

**Your Team Name on Kaggle Leaderboard**: LavaPoke

**Number of Teammate(s) (excluding yourself)**: [YOU: confirm] Kaggle shows submissions from Eric Sun
and Charlie Xue on the team, and you said Patrick Yang is a teammate, so likely 3.

**NetID of Teammate 1..3 / Comment / Peer Evaluation**: [YOU]

**Code upload** (up to 5 files, 100 MB each): `pokewars_code.zip` (34 KB), only the code that produced
the final submission: `src/pokewars/`, `configs/`, `pyproject.toml` (dependencies only) and a
README for the zip (this repo's `SUBMISSION.md`). No experiments, tests or data. Every teammate
uploads the same file.

**In your own words, describe the method you used (2~3 sentences)**:

> We split the task into recognizing each Pokemon from its noisy silhouette and predicting the battle
> score for the identified pair. For recognition we trained ResNet and ConvNeXt classifiers on the
> labeled images, pseudo-labels for the unlabeled and test images, and synthetic silhouettes rendered
> from PokeAPI's official artwork and HOME sprites (including alternate forms) with a renderer fitted to
> the real images' difficulty levels; the final submission averages 5 model pairs (1 ResNet, 4 ConvNeXt)
> from these 2 recipes. For scoring we trained a neural matchup model on PokeAPI base stats, types,
> movesets and abilities, and combined the two through a probability-weighted pair posterior that
> enforces the dataset's pairing rules (first id smaller, no pair repeated) across all rows.

**What AI and/or agent tools you used and how you used them?**:

> We used Claude Code (Anthropic) as the main coding agent: it wrote and ran the training and
> prediction pipeline, managed rented cloud GPUs, and ran experiments against a held-out validation
> split. Claude sub-agents ran parallel research tasks (fitting the synthetic renderer to real images,
> searching test-time augmentation, error analysis) and audited the final code. We used OpenAI Codex
> for independent second opinions and code reviews, and the open-source tool hillclimb to search
> matchup-model designs. Every result was checked on our own held-out split before use.

**About how long you spent on the competition?**: [YOU] For reference: active work ran from Dec 5 to
Dec 7, about 2.5 days with compute running almost continuously (about 100 rented GPU-hours).

**Comment / Feedback to the Competition** (optional, draft):

> A fun, well-designed problem: the two-stage structure (recognition, then matchup) rewarded
> understanding the data generator over just scaling models. The pairing rules (first id smaller, no
> repeated pair) were a nice hidden lever.

## External data (no form field; stated in the method and here for reference)

All from PokeAPI's public GitHub repositories, no pretrained models:
- sprites (github.com/PokeAPI/sprites): official artwork and HOME renders incl. alternate forms, used
  to map anonymous ids to species and as silhouettes for synthetic training images
- data tables (github.com/PokeAPI/pokeapi, data/v2/csv): stats, types, type chart, moves, learnsets,
  abilities, used as matchup-model features

## Selected submissions

- sub_v18_clean.csv: Kaggle 84.82, 10 models trained with the repo's code (the final)
- sub_v17_6models.csv: Kaggle 84.24, 6 models (earlier scripts), the backup

## Questions people asked

See FAQ.md: final score and private-board risk, local vs Kaggle gap, overfitting, the
method, external data, model and parameter counts, code size and checks, compute and cost.
