# read the matcher scores: alone, on ensemble errors, and blended with the ensemble (weight picked on the other half)
import sys, numpy as np
S = sys.argv[1]; z = np.load(S + "/match_scores.npz"); sc, top, true, nn = z["sc"], z["top"], z["true"], int(z["nn"]); qi = z["qi"]
H = np.load(S + "/hold_probs.npz"); P = (H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3; P /= P.sum(1, keepdims=True)
pv = np.take_along_axis(P[qi], top, 1); n = len(qi); ll = -0.5 * np.log(1 - np.clip(sc, 0, 0.999) ** 2)
ens = top[:, 0] == true; intop = (top == true[:, None]).any(1); mpick = top[np.arange(n), sc.argmax(1)] == true
tr_sc = np.where(top == true[:, None], sc, np.nan); ts = np.nanmax(np.where(intop[:, None], tr_sc, -1), 1)
for nm, s in [("noisiest decile", slice(0, nn)), ("random held-out", slice(nn, n))]:
    e, m, it = ens[s], mpick[s], intop[s]
    print("%s (n=%d): ensemble %.3f | truth in top-10 %.3f | matcher alone (among top-10) %.3f | matcher fixes %d of %d ensemble errors with truth in top-10 | matcher wrong on %d of %d ensemble-correct" % (nm, len(e), e.mean(), it.mean(), m.mean(), (m & ~e & it).sum(), (~e & it).sum(), (~m & e).sum(), e.sum()))
    print("   ncc of the true id: median %.3f | best wrong candidate: median %.3f | true id has the best ncc margin > 0.02: %.3f" % (np.median(ts[s][it]), np.median(np.max(np.where(top[s] == true[s][:, None], -1, sc[s]), 1)), ((ts[s] - np.max(np.where(top[s] == true[s][:, None], -1, sc[s]), 1)) > 0.02).mean()))
half = np.arange(n) % 2 == 0
def acc(beta, m): return (top[np.arange(n), (np.log(pv + 1e-6) + beta * ll).argmax(1)] == true)[m].mean()
betas = [0, 2, 5, 10, 20, 40, 80, 160, 320]
for nm, s in [("noisiest decile", np.arange(n) < nn), ("random held-out", np.arange(n) >= nn)]:
    print(nm, "blend accuracy by weight:", " ".join("%g:%.3f" % (b, acc(b, s)) for b in betas))
    res = []
    for h in (half, ~half):
        b = max(betas, key=lambda b: acc(b, s & h)); res.append(acc(b, s & ~h))
    print("   weight picked on one half, scored on the other: %.3f (ensemble alone %.3f)" % (np.mean(res), acc(0, s)))
