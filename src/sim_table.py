# write sim_table.npy: T[a, b] = 10 * predicted win rate of anon a (first) vs anon b, best variant
import sys, json, numpy as np
sys.path.insert(0, "src")
import sim_battle as sb
v = json.loads(sys.argv[1])
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
a, b = np.meshgrid(np.arange(1, 1026), np.arange(1, 1026), indexing="ij"); a, b = a.ravel(), b.ravel()
T = np.zeros((1026, 1026), np.float32)
for s in range(0, len(a), 100000):
    j = slice(s, s + 100000); T[a[j], b[j]] = 10 * sb.analytic(dex[a[j]], dex[b[j]], v)
np.save("sim_table.npy", T); print("saved", T.shape, json.dumps(v))
