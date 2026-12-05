# Pokéwars

Predict a battle score between 0 and 10 from two noisy, 32 × 32 grayscale Pokémon images. This project uses the labeled images to learn anonymous identities, then estimates matchup scores from observed training battles.

## Run the baseline

The original run used Python 3.13 on Apple silicon. From the repository root, create an environment and download the [course dataset](https://github.com/XTRose29/CS3780-5780-Fa26-Pokewars).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://codeload.github.com/XTRose29/CS3780-5780-Fa26-Pokewars/zip/refs/heads/main -o data/course-data.zip
python train_cnn.py --device mps --epochs 8
```

Use `--device cpu` for CPU training. The script builds a local image cache, validates on 8,000 held-out battles, saves the trained weights to `cnn.pt`, and writes 80,000 predictions to `submission_cnn.csv`. To prevent images shared between battles from leaking into validation, it excludes every training matchup containing either image from a held-out battle.

## Run the stronger model

The following commands reproduce the Apple GPU pipeline. The recognizer averages predictions across several views of each image. The matchup model shares information between identities with similar battle histories and learns from high-confidence identities inferred for training battles with missing labels.

```sh
python vision.py --device mps --epochs 45 --predict
python inference_views.py
for split in val full; do
  args=()
  if [ "$split" = full ]; then args=(--full); fi
  python matchups.py "${args[@]}" --ranks 12
  python battle_graph.py "${args[@]}" --ranks 24 --penalties .12
  python hidden_labels.py "${args[@]}"
  python battle_graph.py "${args[@]}" --pseudo --ranks 64 --penalties .06
  python predict_battles.py "${args[@]}"
done
```

Run the loop in Bash or Zsh. The first pass reports validation RMSE and its equivalent competition score. The second fits the matchup model on the full set of training battles and writes `submission_shape.csv`. Only a Kaggle submission produces a public leaderboard score.
