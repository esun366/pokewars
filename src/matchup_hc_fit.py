# fit the hillclimb-found matchup model (src/matchup_hc_best.py) on our own pair sets and save the score table
# usage: matchup_hc_fit.py split|full OUT.npy
import sys, os, shutil, numpy as np, pandas as pd
sys.path.insert(0, "src")
import matchup_hc_best as M
mode, out = sys.argv[1], sys.argv[2]
src = "hc/problems/matchup/data"; d = f"mdata_{mode}"; os.makedirs(d, exist_ok=True)
for f in ("features.npz", "pseudo.npz", "moves.csv", "pokemon_moves.csv", "move_damage_classes.csv", "pokemon_abilities.csv", "abilities.csv"):
    shutil.copy(f"{src}/{f}", d)
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
keep = np.ones(len(L), bool)
if mode == "split": keep = ~np.isin(L.index.values, np.load("split.npz")["test_rows"])
np.savez(f"{d}/pairs.npz", a=L.pokemon_id1.astype(int).values[keep], b=L.pokemon_id2.astype(int).values[keep], y=L.result.values[keep].astype(np.float32))
T = np.asarray(M.fit(d), dtype=np.float32); np.save(out, T)
if mode == "split":
    np.save(out.replace(".npy", "_valrows.npy"), np.where(~keep)[0])
    a, b, y = L.pokemon_id1.astype(int).values[~keep], L.pokemon_id2.astype(int).values[~keep], L.result.values[~keep]
    print(f"true-id rmse on our local test rows: {np.sqrt(((np.clip(T[a, b], 0, 10) - y) ** 2).mean()):.4f}", flush=True)
print("saved", out, flush=True)
