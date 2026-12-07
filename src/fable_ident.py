# identity-side analysis on the local split: accuracy, calibration, oracle ladder, confusion cost, constraints
# usage: fable_ident.py SCRATCHDIR [T.npy]
import sys, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "src")
import predict; predict.dev = "cpu"
from predict import pair_posterior, expected_score
torch.set_num_threads(6)
S = sys.argv[1]; Tf = sys.argv[2] if len(sys.argv) > 2 else "T_split_realps.npy"
c = np.load("cache.npz"); lab = c["id1"] >= 0
T = torch.tensor(np.load(Tf)); Tn = T.numpy()
vr = np.where(np.isin(np.where(lab)[0], np.load("split.npz")["test_rows"]))[0]
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; pos = np.full(len(c["imgs"]), -1); pos[hold] = np.arange(len(hold))
i1, i2 = pos[L1], pos[L2]
true = np.zeros(len(hold), int); true[i1] = ya; true[i2] = yb
Ms = [H["m%d" % k].astype(np.float32) for k in range(5)]
names = ["s0", "small_c45local", "s10_c45wsl", "s9_c45local", "ens_local"]
print("true-id rmse %.4f" % np.sqrt(((Tn[ya, yb] - yy) ** 2).mean()))
seen0 = torch.zeros(1026, 1026, dtype=torch.bool); seen0[c["id1"][lab], c["id2"][lab]] = True; seen0[ya, yb] = False
def tk(P, k=20):
    v, i = torch.tensor(P[:, 1:]).topk(k, 1); return v, i + 1
def e2e(P, seen=seen0, sharp=2.0, k=20, ret=False):
    Q = P ** sharp; Q /= Q.sum(1, keepdims=True); v, i = tk(Q, k)
    w, A, B = pair_posterior(v[i1], i[i1], v[i2], i[i2], seen)
    pred = expected_score(w, A, B, T).clamp(0, 10).numpy()
    if ret: return pred, w, A, B
    return np.sqrt(((pred - yy) ** 2).mean())
sc = lambda r: 100 * (1 - r / 4.382900214041612)
for nm, P in zip(names, Ms):
    wrong = P.argmax(1) != true
    print(f"{nm}: top1 {1 - wrong.mean():.4f} top2 {np.mean([(true[j] in np.argsort(-P[j])[:2]) for j in range(0, len(P), 5)]):.4f} e2e rmse {e2e(P):.4f}")
ens = (Ms[0] + Ms[1] + Ms[2]) / 3; ens4 = (Ms[0] + Ms[1] + Ms[2] + Ms[3]) / 4
geo = np.exp((np.log(Ms[0] + 1e-6) + np.log(Ms[1] + 1e-6) + np.log(Ms[2] + 1e-6)) / 3); geo /= geo.sum(1, keepdims=True)
for nm, P in [("ens3 arith", ens), ("ens4 arith", ens4), ("ens3 geo", geo)]:
    print(nm, "top1 %.4f" % (P.argmax(1) == true).mean(), " ".join("sharp%g %.4f" % (s, e2e(P, sharp=s)) for s in (1, 1.5, 2, 3, 4)))
P = ens; W = P.argmax(1) != true
# error overlap
w = [m.argmax(1) != true for m in Ms[:3]]
print("wrong counts", [x.sum() for x in w], "all three wrong", (w[0] & w[1] & w[2]).sum(), "any wrong", (w[0] | w[1] | w[2]).sum(), "ens wrong", W.sum())
rank = (P > P[np.arange(len(P)), true][:, None]).sum(1)
print("true-id rank coverage: top1 %.4f top2 %.4f top3 %.4f top5 %.4f top10 %.4f top20 %.4f" % tuple((rank < k).mean() for k in (1, 2, 3, 5, 10, 20)))
# bootstrap ci
pred, wj, A, B = e2e(P, ret=True); err = pred - yy; rs = np.random.RandomState(0)
bs = [np.sqrt((err[rs.randint(0, len(err), len(err))] ** 2).mean()) for _ in range(500)]
print("baseline e2e rmse %.4f score %.2f bootstrap 95%% CI [%.4f, %.4f]" % (np.sqrt((err ** 2).mean()), sc(np.sqrt((err ** 2).mean())), *np.quantile(bs, [.025, .975])))
# calibration of the pair posterior: predicted variance vs realized squared error
Tg = T[A, B]; var = ((wj * Tg ** 2).sum((1, 2)) - (wj * Tg).sum((1, 2)) ** 2).numpy()
print("mean posterior variance of T %.4f (+ matchup mse 0.21 = %.4f) vs realized mse %.4f" % (var.mean(), var.mean() + 0.21, (err ** 2).mean()))
q = np.quantile(var, [0, .5, .7, .8, .9, .95, .99, 1]); 
for lo, hi in zip(q[:-1], q[1:]):
    m = (var >= lo) & (var <= hi); print("  var bin [%.3f, %.3f] n=%d predicted mse %.3f realized %.3f share of total SE %.3f" % (lo, hi, m.sum(), var[m].mean(), (err[m] ** 2).mean(), (err[m] ** 2).sum() / (err ** 2).sum()))
mp_ = P.max(1); print("image reliability (ens3, sharp 1):")
for lo, hi in [(0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)]:
    m = (mp_ >= lo) & (mp_ < hi); print("  maxprob [%.2f, %.2f) n=%d frac %.3f mean conf %.3f acc %.3f share of errors %.3f" % (lo, hi, m.sum(), m.mean(), mp_[m].mean(), 1 - W[m].mean(), W[m].sum() / W.sum()))
# pair status
okp = ~W[i1] & ~W[i2]; print("rows with both argmax right %.4f; rmse there %.4f; rmse on rows with a wrong image %.4f; share of SE from those %.3f" % (okp.mean(), np.sqrt((err[okp] ** 2).mean()), np.sqrt((err[~okp] ** 2).mean()), (err[~okp] ** 2).sum() / (err ** 2).sum()))
# oracle ladder
onehot = lambda ids: np.eye(1026, dtype=np.float32)[ids]
wi = np.where(W)[0]; rs = np.random.RandomState(1); order = rs.permutation(wi)
print("oracle ladder (fix a random share of wrong images to truth; table T=%s):" % Tf)
for fr in (0, .25, .5, .75, .9, 1.0):
    Q = P.copy(); fix = order[:int(fr * len(order))]; Q[fix] = onehot(true[fix]); r = e2e(Q)
    print("  fix %.2f -> img acc %.4f rmse %.4f score %.2f" % (fr, (Q.argmax(1) == true).mean(), r, sc(r)))
# hard argmax vs expectation; perfect reranker in top-k
r = e2e(onehot(P.argmax(1))); print("hard argmax ids: rmse %.4f" % r)
for k in (2, 3, 5, 10):
    Q = P.copy(); fix = np.where(rank < k)[0]; Q[fix] = onehot(true[fix]); print("  perfect reranker within top-%d: acc %.4f rmse %.4f score %.2f" % (k, (rank < k).mean(), e2e(Q), sc(e2e(Q))))
# cost of confusions: T-row distance between true and predicted id vs random id pairs
t, g = true[W], P.argmax(1)[W]
def rowdist(x, z):
    R = np.where(np.arange(1026)[None, :] > np.maximum(x, z)[:, None], (Tn[x] - Tn[z]) ** 2, np.nan)[:, 1:]
    Cc = np.where(np.arange(1026)[None, :] < np.minimum(x, z)[:, None], (Tn[:, x].T - Tn[:, z].T) ** 2, np.nan)[:, 1:]
    return np.sqrt(np.nanmean(np.concatenate([R, Cc], 1), 1))
dc = rowdist(t, g); rr = rs.randint(1, 1026, (2000, 2)); dr = rowdist(rr[:, 0], rr[:, 1])
print("rms T difference between true id and confused id: median %.2f mean %.2f ; random id pairs: median %.2f mean %.2f" % (np.median(dc), dc.mean(), np.median(dr), dr.mean()))
cp = t * 1026 + g; u, cn = np.unique(np.minimum(t, g) * 1026 + np.maximum(t, g), return_counts=True)
print("wrong images %d, distinct confused unordered id pairs %d, top-50 pairs cover %.3f of errors; errors per id: ids with >=5 errors %d cover %.3f" % (len(t), len(u), np.sort(cn)[::-1][:50].sum() / len(t), (np.bincount(t, minlength=1026) >= 5).sum(), np.bincount(t, minlength=1026)[np.bincount(t, minlength=1026) >= 5].sum() / len(t)))
# real-feature similarity of confusions
mpz = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mpz["anon"]] = mpz["dex"]
print("  confused dex examples (true->guess):", [(int(dex[x]), int(dex[z])) for x, z in zip(t[:25], g[:25])])
# seen-constraint strength
ps = np.load("pseudo_pairs_split.npz"); seen1 = seen0.clone(); seen1[ps["a"], ps["b"]] = True
tri = torch.triu(torch.ones(1026, 1026, dtype=torch.bool), 1); tri[0] = False
print("allowed-pair mask: labeled-only excludes %.3f of a<b pairs; +pseudo %.3f" % ((seen0 & tri).sum() / tri.sum(), (seen1 & tri).sum() / tri.sum()))
none = torch.zeros_like(seen0); print("  no seen mask: rmse %.4f | labeled seen: %.4f | +pseudo pairs: %.4f" % (e2e(P, none), e2e(P, seen0), e2e(P, seen1)))
for frac in (0.5, 0.65, 0.8, 0.9, 0.98):
    extra = seen1.clone(); free = (~seen1 & tri); free[ya, yb] = False; idx = free.nonzero(); need = int(frac * tri.sum()) - int((seen1 & tri).sum())
    if need > 0:
        sel = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:need]]; extra[sel[:, 0], sel[:, 1]] = True
    print("  seen mask covering %.2f of a<b pairs (true pair kept free): rmse %.4f" % (frac, e2e(P, extra)))
nolt = lambda: None
# a<b constraint value
Q = P ** 2; Q /= Q.sum(1, keepdims=True); v, i = tk(Q)
j = v[i1][:, :, None] * v[i2][:, None, :]; j = j / j.sum((1, 2), keepdim=True); AA = i[i1][:, :, None].expand_as(j); BB = i[i2][:, None, :].expand_as(j)
pr = (j * T[torch.minimum(AA, BB), torch.maximum(AA, BB)]).sum((1, 2)).numpy(); print("  no constraints at all (independent posteriors): rmse %.4f" % np.sqrt(((pr - yy) ** 2).mean()))
# where errors live: noise level and silhouette area
im = c["imgs"][hold].astype(np.float32); med = np.stack([ndimage.median_filter(x, 3) for x in im]); noise = np.abs(im - med).reshape(len(im), -1).mean(1)
contrast = np.quantile(med.reshape(len(im), -1), .9, axis=1) - np.quantile(med.reshape(len(im), -1), .1, axis=1); snr = contrast / (noise + 1)
for nm, f in [("noise", noise), ("contrast", contrast), ("contrast/noise", snr)]:
    qs = np.quantile(f, np.linspace(0, 1, 11)); print("  error rate by %s decile:" % nm, " ".join("%.3f" % W[(f >= lo) & (f <= hi)].mean() for lo, hi in zip(qs[:-1], qs[1:])))
print("  share of errors in lowest-snr 20%% of images: %.3f" % (W[snr <= np.quantile(snr, .2)].sum() / W.sum()))
# count structure on unlabeled and test images
E = np.load(S + "/ens3_all.npy", mmap_mode="r"); u = ~lab
for nm, idx in [("unlabeled train imgs", np.unique(np.concatenate([c["tr1"][u], c["tr2"][u]]))), ("test pos1", c["te1"]), ("test pos2", c["te2"]), ("test all", np.concatenate([c["te1"], c["te2"]])), ("held-out labeled imgs", hold)]:
    am = np.concatenate([np.asarray(E[idx[s:s + 20000]]).argmax(1) for s in range(0, len(idx), 20000)]); cnt = np.bincount(am, minlength=1026)[1:]
    soft = sum(np.asarray(E[idx[s:s + 20000]]).astype(np.float32).sum(0) for s in range(0, len(idx), 20000))[1:]
    print("  %s: n=%d argmax count per id mean %.1f std %.2f min %d max %d | soft count std %.2f | first ids %s last ids %s" % (nm, len(idx), cnt.mean(), cnt.std(), cnt.min(), cnt.max(), soft.std(), cnt[:4], cnt[-4:]))
