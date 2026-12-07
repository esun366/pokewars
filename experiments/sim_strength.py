# mapping-free check: sorted per-pokemon mean score of a variant vs sorted per-anon-id mean score
import sys, json, numpy as np
sys.path.insert(0, "src")
import sim_battle as sb
lab = np.sort(np.load("sim_anon_strength.npy")[1:])
rng = np.random.default_rng(0); m = 120
a = np.repeat(np.arange(1, 1026), m); b = rng.integers(1, 1026, len(a)); first = rng.random(len(a)) < 0.5
x = np.where(first, a, b); y = np.where(first, b, a)
for v in (json.loads(s) for s in sys.argv[1:]):
    det = v.get("move", "higher") in ("higher", "best", "type1", "none")
    p = sb.analytic(x, y, v) if det else sb.simulate(x, y, v, n=64)
    sc = 10 * np.where(first, p, 1 - p)
    st = np.sort(sc.reshape(1025, m).mean(1))
    print(f"strength sorted-L1 {np.abs(st - lab).mean():.3f} q {np.quantile(st, [0, .1, .5, .9, 1]).round(2).tolist()} {json.dumps(v)}", flush=True)
