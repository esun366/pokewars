# label stats: histogram of win counts, repeated pairs noise, per-anon-id strength
import pandas as pd, numpy as np
d = pd.read_csv("data/train.csv", usecols=["pokemon_id1","pokemon_id2","result"])
w = np.round(d.result*204.8).astype(int)
print("rows", len(d), "odd frac", (w%2).mean())
bins = [0,1,2048//64,2048//8,1024,2048-256,2048-32,2047,2048,2049]
h,_ = np.histogram(w, bins); print("hist bins", bins); print((h/len(w)).round(4))
print("odd frac by interior:", (w[(w>0)&(w<2048)]%2).mean())
odd = w[w%2==1]; print("odd win-count quantiles", np.quantile(odd,[.05,.25,.5,.75,.95]))
L = d.dropna().astype({"pokemon_id1":int,"pokemon_id2":int})
g = L.groupby(["pokemon_id1","pokemon_id2"]).result
s = g.agg(["count","std","mean"]); r = s[s["count"]>1]
print("labeled rows", len(L), "unique pairs", len(s), "repeated pairs", len(r), "mean within-pair std", r["std"].mean(), "max", r["std"].max())
# per-id strength: mean result as first, 10-result as second
ids = np.concatenate([L.pokemon_id1, L.pokemon_id2]); sc = np.concatenate([L.result, 10-L.result])
st = pd.Series(sc).groupby(ids).mean()
np.save("sim_anon_strength.npy", st.reindex(range(1026)).fillna(5).values)
print("strength quantiles", st.quantile([0,.1,.5,.9,1]).round(2).tolist())
