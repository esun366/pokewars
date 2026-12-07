# compare the outcome histogram of each variant on random dex pairs to the label histogram
# (mapping-free: the anon->dex mapping is a permutation, so the marginal does not depend on it)
import sys, json, numpy as np
sys.path.insert(0, "src")
import sim_battle as sb
LAB = np.array([0.1688, 0.1064, 0.1076, 0.117, 0.1184, 0.1038, 0.1086, 0.0006, 0.1688])
BINS = [0, 1, 32, 256, 1024, 1792, 2016, 2047, 2048, 2049]
rng = np.random.default_rng(0)
a = rng.integers(1, 1026, 6000); b = rng.integers(1, 1026, 6000); k = a != b; a, b = a[k], b[k]
def hist(pw):
    w = rng.binomial(2048, np.clip(pw, 0, 1)); h, _ = np.histogram(w, BINS); return h / len(w)
def run(v):
    pw = sb.analytic(a, b, v) if v.get("move", "higher") in ("higher", "best", "type1", "none") else sb.simulate(a, b, v, n=512)
    h = hist(pw); print(f"L1 {np.abs(h - LAB).sum():.3f} ext {h[0] + h[-1]:.3f} hist {h.round(3).tolist()} {json.dumps(v)}", flush=True)
vs = [dict(), dict(crit=1/24), dict(acc=0.9), dict(acc=0.9, crit=1/24), dict(acc=0.8), dict(acc=0.7),
      dict(level=100), dict(stats="level"), dict(stats="level", level=100), dict(power=40), dict(power=120),
      dict(move="best"), dict(move="rand_type"), dict(move="rand_all"), dict(move="rand_all", acc=0.9, crit=1/24),
      dict(rand=(0.5, 1.0)), dict(rand=(0.0, 1.0)), dict(crit=0.25, crit_mult=2)]
for v in (json.loads(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else vs: run(v)
