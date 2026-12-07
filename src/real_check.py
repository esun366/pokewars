# direct checks: does per-id strength track real base stats, and does score track type advantage?
import sys, numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, "src")
from realfeat import real_features, effectiveness
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
types, stats, chart = real_features(); eff = effectiveness(types, chart)
tr = pd.read_csv("data/train.csv"); L = tr[tr.pokemon_id1.notna()]
a = L.pokemon_id1.astype(int).values; b = L.pokemon_id2.astype(int).values; y = L.result.values
print("y std", y.std().round(3))
A, B, Y = torch.tensor(a), torch.tensor(b), torch.tensor(y, dtype=torch.float32)
s = torch.zeros(1026, requires_grad=True); opt = torch.optim.Adam([s], 0.05)
for _ in range(1500):
    opt.zero_grad(); F.binary_cross_entropy_with_logits(s[A] - s[B], Y / 10).backward(); opt.step()
s = s.detach().numpy()[1:]; st = stats[dex[1:]]
for k, n in enumerate(["hp", "atk", "def", "spa", "spd", "spe"]): print(f"spearman(strength, {n}) {spearmanr(s, st[:, k])[0]:.3f}")
print(f"spearman(strength, base total) {spearmanr(s, st.sum(1))[0]:.3f}")
adv = np.log2(eff[dex[a], dex[b]] + 0.125) - np.log2(eff[dex[b], dex[a]] + 0.125)
df = pd.DataFrame({"adv": np.round(adv, 1), "y": y}).groupby("adv").y.agg(["mean", "count"])
print(df[df["count"] > 500].round(2).to_string())
