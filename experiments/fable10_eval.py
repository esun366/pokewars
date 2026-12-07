# end-to-end value of a new probs file on the local split (cpu): alone, swapped in for a reference file, and added to the 6-model mean
# usage: fable10_eval.py SCRATCH NEW.npz [REF.npz]
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fable5_soft import soft_reserve
torch.set_num_threads(10); S, NEW = sys.argv[1], sys.argv[2]; REF = sys.argv[3] if len(sys.argv) > 3 else "probs_s191_split_locfit2.npz"
c = np.load("cache.npz"); lab = c["id1"] >= 0; u = ~lab
T = torch.tensor(np.load("T_split_hc.npy")).float(); vr = np.load("T_split_hc_valrows.npy")
ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ya, yb] = False
r1 = np.concatenate([c["tr1"][lab][vr], c["te1"], c["tr1"][u]]); r2 = np.concatenate([c["tr2"][lab][vr], c["te2"], c["tr2"][u]])
yobs = np.concatenate([np.full(len(vr) + len(c["te1"]), np.nan, np.float32), c["y"][u].astype(np.float32)]); n = len(vr)
h = np.load(S + "/hold.npz"); hi, hid = h["hi"], h["hid"]
def ev(P, tag):
    top = (P[hi].argmax(1) == hid); P = P.astype(np.float32) ** 2; P /= P.sum(1, keepdims=True)
    pred, mp, cf = soft_reserve(P, r1, r2, T, seen, yobs); e = (np.clip(pred[:n], 0, 10) - yy) ** 2; r = np.sqrt(e.mean()); ok = (mp[:n, 0] == ya) & (mp[:n, 1] == yb)
    print(f"{tag}: image top-1 {top.mean():.4f} | rmse {r:.4f} score {100 * (1 - r / 4.382900214041612):.2f} pair acc {ok.mean():.4f}", flush=True); return top, e
E6 = np.load(S + "/ens6.npy").astype(np.float32); new = np.load(NEW)["P"].astype(np.float32); ref = np.load(REF)["P"].astype(np.float32)
t_ref, e_ref = ev(ref, "reference alone"); t_new, e_new = ev(new, "new alone")
print("new vs reference: fixed %d broke %d images" % ((t_new & ~t_ref).sum(), (~t_new & t_ref).sum()))
t6, e6 = ev(E6, "6-model mean"); t6s, e6s = ev(E6 + (new - ref) / 6, "6-model mean, new in place of reference"); t7, e7 = ev((E6 * 6 + new) / 7, "7 models (6 + new)"); t8, e8 = ev((E6 * 6 + 2 * new) / 8, "6 + new with weight 2")
print("6-model mean wrong images: %d; new model right on %d of them (%.1f%%); swap: fixed %d broke %d" % ((~t6).sum(), (t_new & ~t6).sum(), 100 * (t_new & ~t6).sum() / (~t6).sum(), (t6s & ~t6).sum(), (~t6s & t6).sum()))
rs = np.random.RandomState(0); d = e6 - e6s; b = [np.sqrt(e6[i].mean()) - np.sqrt(e6s[i].mean()) for i in (rs.randint(0, n, n) for _ in range(1000))]
print("paired bootstrap of the rmse gain from the swap: mean %.4f, 95%% interval %.4f to %.4f" % (np.mean(b), *np.quantile(b, [.025, .975])))
