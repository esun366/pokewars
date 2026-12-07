# pair-posterior stage variants on the local split: pool = 8,000 val rows + 80,000 test rows + 79,200 unlabeled
# train rows (these carry observed scores). hard reservation (as pipeline.reserve), iterated hard, soft, score sigma,
# sharpening power and top-k. usage: fable5_pair.py SCRATCH   (uses the 3-model mean probs in SCRATCH/ens3_all.npy)
import sys, numpy as np, torch
dev = "cuda" if torch.cuda.is_available() else "cpu"; S = sys.argv[1]
c = np.load("cache.npz"); lab = c["id1"] >= 0; T = torch.tensor(np.load("T_split_hc.npy"), device=dev); vr = np.load("T_split_hc_valrows.npy")
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]; u = ~lab
r1 = np.concatenate([L1, c["te1"], c["tr1"][u]]); r2 = np.concatenate([L2, c["te2"], c["tr2"][u]]); nv, nt = len(vr), len(c["te1"]); N = len(r1)
yobs = torch.full((N,), float("nan"), device=dev); yobs[nv + nt:] = torch.tensor(c["y"][u], device=dev); isu = torch.zeros(N, dtype=torch.bool, device=dev); isu[nv + nt:] = True
base = torch.zeros(1026, 1026, dtype=torch.bool, device=dev); base[c["id1"][lab], c["id2"][lab]] = True; base[ya, yb] = False
E = np.load(S + "/ens3_all.npy", mmap_mode="r"); need = np.unique(np.concatenate([r1, r2])); pos = np.zeros(len(c["imgs"]), int); pos[need] = np.arange(len(need)); Pn = torch.tensor(np.asarray(E[need]).astype(np.float32)[:, 1:], device=dev)
sc = lambda r: 100 * (1 - r / 4.382900214041612); yv = torch.tensor(yy, device=dev)
def setup(sharp=2.0, k=20, sigma=1.0):
    Q = Pn ** sharp; Q /= Q.sum(1, keepdim=True); v, i = Q.topk(k, 1); i = i + 1; p1, p2 = torch.tensor(pos[r1], device=dev), torch.tensor(pos[r2], device=dev)
    J = v[p1][:, :, None] * v[p2][:, None, :]; A = i[p1][:, :, None].expand_as(J); B = i[p2][:, None, :].expand_as(J); key = A * 1026 + B; TA = T.flatten()[key]
    lk = torch.where(isu[:, None, None], torch.exp(-(TA - torch.nan_to_num(yobs)[:, None, None]) ** 2 / (2 * sigma ** 2)), torch.ones_like(J))
    return J * lk * (A < B), key, TA
def norm(w, fb):
    t = w.sum((1, 2), keepdim=True); return torch.where(t > 1e-12, w / t.clamp(min=1e-30), fb / fb.sum((1, 2), keepdim=True).clamp(min=1e-30))
def rmse(w, TA): return float(((w[:nv] * TA[:nv]).sum((1, 2)).clamp(0, 10) - yv).pow(2).mean().sqrt())
def pairacc(w, key): return float((key[:nv].flatten(1).gather(1, w[:nv].flatten(1).argmax(1)[:, None])[:, 0] == torch.tensor(ya * 1026 + yb, device=dev)).float().mean())
def hard(W0, key, TA, thr, rounds=1, pool=None, thr_u=None):
    # as pipeline.reserve: a confident row's top pair is forbidden to all other rows; rounds > 1 re-claims from the new posteriors
    seen = base.flatten(); w = norm(W0 * ~seen[key], W0); out = []
    pool = torch.ones(N, dtype=torch.bool, device=dev) if pool is None else pool
    for _ in range(rounds):
        cf, m = w.flatten(1).max(1); mk = key.flatten(1).gather(1, m[:, None])[:, 0]; t = torch.where(isu, torch.full_like(cf, thr_u if thr_u is not None else thr), torch.full_like(cf, thr))
        cl = (cf >= t) & pool; s2 = seen.clone(); s2[mk[cl]] = True; own = cl[:, None, None] & (key == mk[:, None, None])
        w = norm(W0 * (~s2[key] | own), W0); out.append((rmse(w, TA), pairacc(w, key)))
    return out
def soft(W0, key, TA, rounds=4, damp=1.0):
    # each pair weight times the chance that no other row owns that pair: prod over other rows of (1 - p_other(pair))
    W0 = W0 * ~base.flatten()[key]; w = norm(W0, W0); out = []; lf = torch.zeros_like(w)
    for _ in range(rounds):
        l1 = torch.log1p(-w.clamp(max=1 - 1e-4)); Lt = torch.zeros(1026 * 1026, device=dev).index_put_((key.flatten(),), l1.flatten(), accumulate=True)
        lf = (1 - damp) * lf + damp * (Lt[key] - l1); w = norm(W0 * torch.exp(lf), W0); out.append((rmse(w, TA), pairacc(w, key)))
    return out
fmt = lambda o: " | ".join("%.4f (%.2f, pair %.4f)" % (r, sc(r), a) for r, a in o)
FULL = len(sys.argv) < 3; W0, key, TA = setup()
if FULL: w = norm(W0 * ~base.flatten()[key], W0); print("no reservation, unlabeled rows unused: rmse %.4f (%.2f)" % (rmse(w, TA), sc(rmse(w, TA))))
# reference as in eval_reserve.py: unlabeled rows become hard pseudo pairs (conf > 0.5, unique), then val+test rows reserve at 0.97
if FULL: ref = hard(W0, key, TA, 0.97, 1, pool=torch.ones(N, dtype=torch.bool, device=dev), thr_u=0.5); print("REFERENCE hard 0.97 (unlabeled rows claim at 0.5): rmse, score, pair acc:", fmt(ref), flush=True)
if FULL:
  for thr, tu in [(0.97, 0.97), (0.9, 0.5), (0.7, 0.5), (0.5, 0.5)]: print("hard thr %.2f / unlabeled %.2f, rounds 1..3:" % (thr, tu), fmt(hard(W0, key, TA, thr, 3, thr_u=tu)), flush=True)
if FULL: print("soft, rounds 1..4:", fmt(soft(W0, key, TA)), flush=True); print("soft damp 0.5, rounds 1..6:", fmt(soft(W0, key, TA, 6, 0.5)), flush=True)
del W0, key, TA; torch.cuda.empty_cache()
for sg in (0.5, 0.3, 0.22, 0.15):
    W, k2, T2 = setup(sigma=sg); print("sigma %.2f: hard 0.97/0.5 %s || soft r3 %s" % (sg, fmt(hard(W, k2, T2, 0.97, 1, thr_u=0.5)), fmt(soft(W, k2, T2, 3)[-1:])), flush=True); del W, k2, T2; torch.cuda.empty_cache()

for sh in (1.5, 3.0):
    W, k2, T2 = setup(sharp=sh, sigma=0.3); print("sharpen %.1f, sigma 0.3: hard %s || soft r3 %s" % (sh, fmt(hard(W, k2, T2, 0.97, 1, thr_u=0.5)), fmt(soft(W, k2, T2, 3)[-1:])), flush=True); del W, k2, T2; torch.cuda.empty_cache()

for k in (10, 32):
    W, k2, T2 = setup(k=k, sigma=0.3); print("top-k %d, sigma 0.3: hard %s || soft r3 %s" % (k, fmt(hard(W, k2, T2, 0.97, 1, thr_u=0.5)), fmt(soft(W, k2, T2, 3)[-1:])), flush=True); del W, k2, T2; torch.cuda.empty_cache()
