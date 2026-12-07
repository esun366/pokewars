# diagnostics: baselines and residual breakdowns for a variant on the 20k subset
import sys, json, numpy as np
sys.path.insert(0, "src")
from sim_eval import A, B, r, predict, rmse, calib, sb
from realfeat import real_features
types, stats, chart = real_features()
print("const rmse", np.sqrt(np.mean((r - r.mean()) ** 2)), "mean r", r.mean())
bd = stats[A].sum(1) - stats[B].sum(1)
for s in [20, 40, 60, 100]:
    print("bst logistic scale", s, "rmse", rmse(1 / (1 + np.exp(-bd / s))))
v = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
p = predict(v)
print("corr pred r", np.corrcoef(p, r)[0, 1], "corr bstdiff r", np.corrcoef(bd, r)[0, 1])
ex = (r == 0) | (r == 10)
print("label extremes", ex.mean(), "pred extremes", ((p < 1e-3) | (p > 1 - 1e-3)).mean())
print("when label=10: mean pred", p[r == 10].mean(), " label=0:", p[r == 0].mean())
fa = stats[A, 5] > stats[B, 5]
for nm, m in [("a faster", fa), ("b faster", stats[A, 5] < stats[B, 5])]:
    print(nm, "n", m.sum(), "mean r", r[m].mean().round(2), "mean pred", (10 * p[m]).mean().round(2))
