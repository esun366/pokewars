# does recalibrating the classifier probabilities help? map each image's top probability to its measured
# accuracy (binned, monotone), rescale the rest, 2-fold over val rows; compare with plain sharpening
import sys, numpy as np, torch
sys.path.insert(0, "src")
import predict; predict.dev = "cpu"
from predict import pair_posterior, expected_score
S = sys.argv[1]; T = torch.tensor(np.load(sys.argv[2])); c = np.load("cache.npz"); lab = c["id1"] >= 0
vr = np.where(np.isin(np.where(lab)[0], np.load("split.npz")["test_rows"]))[0]
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; pos = np.full(len(c["imgs"]), -1); pos[hold] = np.arange(len(hold)); i1, i2 = pos[L1], pos[L2]
true = np.zeros(len(hold), int); true[i1] = ya; true[i2] = yb
P = (H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3; P /= P.sum(1, keepdims=True)
seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[c["id1"][lab], c["id2"][lab]] = True; ps = np.load("pseudo_pairs_split.npz"); seen[ps["a"], ps["b"]] = True; seen[ya, yb] = False
def pred(Q, rows):
    v, i = torch.tensor(Q[:, 1:]).topk(20, 1); i = i + 1; w, A, B = pair_posterior(v[i1[rows]], i[i1[rows]], v[i2[rows]], i[i2[rows]], seen)
    return expected_score(w, A, B, T).clamp(0, 10).numpy()
def sharp(Q, s): R = Q ** s; return R / R.sum(1, keepdims=True)
def remap(Q, fit_imgs):
    top = Q.max(1); ok = Q.argmax(1) == true; qs = np.quantile(top[fit_imgs], np.linspace(0, 1, 16)); xs, ys = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = fit_imgs & (top >= lo) & (top <= hi); xs.append(top[m].mean()); ys.append((ok[m].sum() + 0.5) / (m.sum() + 1))
    ys = np.maximum.accumulate(ys); f = np.interp(top, xs, ys); R = Q.copy(); am = Q.argmax(1); rest = 1 - top
    R *= ((1 - f) / np.maximum(rest, 1e-9))[:, None]; R[np.arange(len(Q)), am] = f; return R
fold = np.arange(len(vr)) % 2; res = {}
for name, fn in [("sharpen 1", lambda Q, m: Q), ("sharpen 2", lambda Q, m: sharp(Q, 2)), ("top-prob remap", remap), ("sharpen 1.5 then remap", lambda Q, m: remap(sharp(Q, 1.5), m)), ("sharpen 2 then remap", lambda Q, m: remap(sharp(Q, 2), m))]:
    out = np.zeros(len(vr))
    for f in (0, 1):
        fit = np.zeros(len(hold), bool); fit[i1[fold != f]] = True; fit[i2[fold != f]] = True
        out[fold == f] = pred(fn(P, fit), np.where(fold == f)[0])
    print("%-24s rmse %.4f" % (name, np.sqrt(((out - yy) ** 2).mean())), flush=True)
