# rmse of simulator variants vs train labels, through the anon->dex mapping in mapping.npz
# usage: sim_eval.py [all] ['{"variant": ...}' ...]
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "src")
import sim_battle as sb
from realfeat import real_features

mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
d = pd.read_csv("data/train.csv", usecols=["pokemon_id1", "pokemon_id2", "result"]).dropna()
x = d.pokemon_id1.values.astype(int); y = d.pokemon_id2.values.astype(int); r = d.result.values
full = "all" in sys.argv[1:]
args = [s for s in sys.argv[1:] if s != "all"]
if not full:
    k = np.random.default_rng(0).choice(len(r), 20000, replace=False); x, y, r = x[k], y[k], r[k]
A, B = dex[x], dex[y]

def predict(v, n=512):
    det = v.get("move", "higher") in ("higher", "best", "type1", "none")
    return sb.analytic(A, B, v) if det else sb.simulate(A, B, v, n=n)

def rmse(p): return np.sqrt(np.mean((10 * p - r) ** 2))

def calib(p):
    z = np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    f = lambda w: np.mean((10 / (1 + np.exp(-(w[0] * z + w[1]))) - r) ** 2)
    w = minimize(f, [1.0, 0.0], method="Nelder-Mead").x
    return np.sqrt(f(w)), w

def report(v, p):
    c, w = calib(p)
    print(f"rmse {rmse(p):.4f} calib {c:.4f} (a={w[0]:.2f} b={w[1]:.2f}) n={len(r)} {json.dumps(v)}", flush=True)

if __name__ == "__main__":
    vs = [json.loads(s) for s in args] or [{}]
    for v in vs: report(v, predict(v))
