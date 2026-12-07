import pandas as pd, numpy as np
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
print("label frac", tr.pokemon_id1.notna().mean(), "both", (tr.pokemon_id1.notna()&tr.pokemon_id2.notna()).mean())
print("y quantiles", np.quantile(tr.result,[0,.05,.1,.25,.5,.75,.9,.95,1]).round(3))
print("frac exactly 0/10/5", (tr.result==0).mean(), (tr.result==10).mean(), (tr.result==5).mean())
L = tr.dropna(subset=["pokemon_id1"])
print("unique ids", pd.concat([L.pokemon_id1,L.pokemon_id2]).nunique())
print("images unique train", pd.concat([tr.noisy_image1,tr.noisy_image2]).nunique(), "of", 2*len(tr))
print("test imgs in train", pd.concat([te.noisy_image1,te.noisy_image2]).isin(pd.concat([tr.noisy_image1,tr.noisy_image2])).mean())
# same image -> same id?
s = pd.concat([L[["noisy_image1","pokemon_id1"]].set_axis(["img","id"],axis=1), L[["noisy_image2","pokemon_id2"]].set_axis(["img","id"],axis=1)])
print("ids per img max", s.groupby("img").id.nunique().max(), "imgs per id median", s.groupby("id").img.nunique().median())
# pair determinism and antisymmetry
g = L.groupby(["pokemon_id1","pokemon_id2"]).result
st = g.agg(["count","std","mean"])
print("pairs", len(st), "repeated", (st["count"]>1).sum(), "mean within-pair std", st["std"].mean())
m = st["mean"].to_dict()
d = [(v, m[(b,a)]) for (a,b),v in m.items() if (b,a) in m and a!=b]
d = np.array(d); print("swapped pairs", len(d), "corr(y, 10-y_swapped)", np.corrcoef(d[:,0], 10-d[:,1])[0,1] if len(d) else None, "rms", np.sqrt(((d[:,0]-(10-d[:,1]))**2).mean()) if len(d) else None)
self_ = L[L.pokemon_id1==L.pokemon_id2].result; print("self matches", len(self_), self_.describe().round(3).to_dict())
