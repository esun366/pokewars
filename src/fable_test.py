# on the real test rows: do the pair rules hold, is there shift vs the local split, and what does
# excluding other test rows' confident pairs do to the predictions
import sys, numpy as np, torch
sys.path.insert(0, "src")
import predict; predict.dev = "cpu"
from predict import pair_posterior, expected_score
torch.set_num_threads(4); S = sys.argv[1]
c = np.load("cache.npz"); lab = c["id1"] >= 0; T = torch.tensor(np.load("T_split_realps.npy"))
E = np.load(S + "/ens3_all.npy", mmap_mode="r"); te1, te2 = c["te1"], c["te2"]
def tk(idx, sharp=2.0, k=20):
    P = torch.tensor(np.asarray(E[idx]).astype(np.float32)[:, 1:]) ** sharp; P /= P.sum(1, keepdim=True); v, i = P.topk(k, 1); return v, i + 1
hold = np.load("split.npz")["hold_img"]
mh = np.asarray(E[hold]).astype(np.float32).max(1); mt = np.concatenate([np.asarray(E[te1[:20000]]).astype(np.float32).max(1), np.asarray(E[te2[:20000]]).astype(np.float32).max(1)])
q = [.05, .1, .25, .5, .75]; print("max prob quantiles 5/10/25/50/75: local held-out", np.round(np.quantile(mh, q), 3), "test", np.round(np.quantile(mt, q), 3))
print("frac max prob < 0.5: held-out %.4f test %.4f" % ((mh < .5).mean(), (mt < .5).mean()))
ps = np.load("pseudo_pairs_split.npz"); seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ps["a"], ps["b"]] = True
v1, i1 = tk(te1); v2, i2 = tk(te2)
# independent argmax: rule checks
a, b = i1[:, 0].numpy(), i2[:, 0].numpy(); cf = (v1[:, 0] * v2[:, 0]).numpy(); hi = cf > 0.9
print("test rows with both images confident (product > 0.9 after sharpening): %.3f" % hi.mean())
print("  among them: a<b %.4f, a==b %.4f, pair already in train (labeled+pseudo) %.4f" % ((a < b)[hi].mean(), (a == b)[hi].mean(), seen[a[hi], b[hi]].float().mean()))
key = a[hi] * 1026 + b[hi]; u, cn = np.unique(key, return_counts=True); print("  confident test pairs %d, distinct %d (expected collisions if pairs were free to repeat: %.0f)" % (len(key), len(u), len(key) ** 2 / 2 / (524800 * 0.52)))
def run(seen):
    out, mp, cfs = [], [], []
    for s in range(0, len(te1), 8000):
        w, A, B = pair_posterior(v1[s:s + 8000], i1[s:s + 8000], v2[s:s + 8000], i2[s:s + 8000], seen)
        out.append(expected_score(w, A, B, T)); f = w.flatten(1); m = f.argmax(1); cfs.append(f.max(1).values)
        mp.append(torch.stack([A.flatten(1).gather(1, m[:, None])[:, 0], B.flatten(1).gather(1, m[:, None])[:, 0]], 1))
    return torch.cat(out).numpy(), torch.cat(mp).numpy(), torch.cat(cfs).numpy()
p0, m0, c0 = run(seen); print("baseline: mean pair confidence %.4f, rows with conf > 0.9: %.4f, < 0.5: %.4f" % (c0.mean(), (c0 > .9).mean(), (c0 < .5).mean()))
p, m, cf_ = p0, m0, c0
for it in range(3):
    # leave-one-out exclusion: a row's own pair must stay allowed, so count claims per pair and exclude pairs claimed by another confident row
    ok = cf_ > 0.9; claim = torch.zeros(1026, 1026, dtype=torch.int32); claim.index_put_((torch.tensor(m[ok, 0]), torch.tensor(m[ok, 1])), torch.ones(int(ok.sum()), dtype=torch.int32), accumulate=True)
    s2 = seen | (claim > 0); out = []
    # rows that own a claim keep their own pair: handle by restoring it per row
    w_all = []
    for s in range(0, len(te1), 8000):
        sl = slice(s, s + 8000); w, A, B = pair_posterior(v1[sl], i1[sl], v2[sl], i2[sl], seen)
        j = (v1[sl][:, :, None] * v2[sl][:, None, :]); own = torch.tensor(ok[sl])[:, None, None] & (A == torch.tensor(m[sl, 0])[:, None, None]) & (B == torch.tensor(m[sl, 1])[:, None, None])
        allow = (A < B) & (~s2[A, B] | (own & (claim[A, B] == 1))); ww = j * allow; tot = ww.sum((1, 2), keepdim=True); ww = torch.where(tot > 1e-12, ww / tot.clamp(min=1e-30), w)
        out.append((ww * T[A, B]).sum((1, 2))); f = ww.flatten(1); mm = f.argmax(1); w_all.append((f.max(1).values, A.flatten(1).gather(1, mm[:, None])[:, 0], B.flatten(1).gather(1, mm[:, None])[:, 0]))
    p = torch.cat(out).numpy(); cf_ = torch.cat([x[0] for x in w_all]).numpy(); m = torch.stack([torch.cat([x[1] for x in w_all]), torch.cat([x[2] for x in w_all])], 1).numpy()
    tri = torch.triu(torch.ones(1026, 1026, dtype=torch.bool), 1); tri[0] = False
    print("round %d: excluded share of a<b pairs %.3f | conf > 0.9: %.4f | rows whose prediction moved > 0.5: %.4f, > 2: %.4f | rms change vs baseline %.4f" % (it, (s2 & tri).sum() / tri.sum(), (cf_ > .9).mean(), (np.abs(p - p0) > .5).mean(), (np.abs(p - p0) > 2).mean(), np.sqrt(((p - p0) ** 2).mean())))
