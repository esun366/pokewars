# mapping strength check: per-anon-id mean score vs the mapped dex's base stat total and speed,
# with a shuffled mapping as the null
import sys, numpy as np
sys.path.insert(0, "src")
from realfeat import real_features
types, stats, chart = real_features()
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
s = np.load("sim_anon_strength.npy")[1:]; d = dex[1:]
print("distinct dex in mapping:", len(np.unique(d)))
bst = stats.sum(1)
for name, f in [("bst", bst), ("speed", stats[:, 5]), ("hp", stats[:, 0])]:
    c = np.corrcoef(s, f[d])[0, 1]; null = np.corrcoef(s, f[np.random.default_rng(0).permutation(d)])[0, 1]
    print(f"corr strength vs {name}: {c:.3f} (shuffled null {null:.3f})")
