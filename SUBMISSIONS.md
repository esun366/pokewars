# Submission log

Upload a file under its own versioned name, so Kaggle's list shows which version each score is.
Local = soft-reservation score on the 8,000-battle local test.

| File | Contents | Local | Kaggle |
|---|---|---|---|
| submission_1.csv | team's earlier submission (Charlie) | | 60.85 |
| sub_v3.csv | 3-CNN ensemble | 71.4 | 69.71 |
| sub_v4.csv | + 2x-wide 80-epoch and synthetic-silhouette models | 78.3 | |
| sub_v7soft.csv | + big synthetic/round-4 model, soft reservation | 79.6 | |
| sub_v8flat.csv | equal weights for every model | 79.8 | |
| sub_v9.csv | + round-6 wide and deep models | 80.0 | |
| sub_v10.csv | + fitted-renderer models, local round-6 model (30 models) | 80.15 | 78.70 |
| sub_v11.csv | fresh ensemble: level-renderer pair + 7 local models, near16 views | 81.84 | |
| sub_v12.csv | + second level-renderer pair | 82.68 | |
| sub_v13.csv | + third level-renderer pair (11 split + 3 full models) | 83.13 | 81.37 |
| sub_v13b.csv | v13 without the 3 oldest ResNets | 83.49 | |
| sub_v13c.csv | v13 without all 6 legacy models (5 split + 3 full) | 84.26 | 82.02 |
| sub_v14s.csv | 3 level-renderer ResNet pairs + 1 ConvNeXt pair (8 models) | 86.39 | 83.47 |
| sub_v16.csv | 1 level-renderer ResNet pair + 1 ConvNeXt pair (4 models) | 86.26 | 83.41 |
| sub_v16f_2full.csv | full-data ResNet + full-data ConvNeXt only (2 models; no local score: both trained on the local test) | | 83.02 |
| sub_v17_6models.csv | v16 + width-2.0 ConvNeXt pair, refitted matchup table (6 models, old code) | 87.02 | 84.24 |
| sub_v18_clean.csv | cleaned code, retrained: 1 ResNet pair + 4 ConvNeXt pairs (10 models), round-9 labels, refitted table | 86.59 | 84.82 |

Final picks: sub_v18_clean.csv (84.82, the cleaned code) and sub_v17_6models.csv (84.24).
Kaggle scores for v4 to v9, v11, v12 and v13b: not uploaded, as far as this log knows.
