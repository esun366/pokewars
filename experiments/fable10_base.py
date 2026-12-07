# baseline on local probs + oracle ladders under the current T and soft reservation (cpu)
# usage: fable10_base.py SCRATCH
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fable5_soft import soft_reserve
torch.set_num_threads(10); S = sys.argv[1]
c = np.load("cache.npz"); lab = c["id1"] >= 0; u = ~lab
T = torch.tensor(np.load("T_split_hc.npy")).float(); vr = np.load("T_split_hc_valrows.npy")
ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ya, yb] = False
r1 = np.concatenate([c["tr1"][lab][vr], c["te1"], c["tr1"][u]]); r2 = np.concatenate([c["tr2"][lab][vr], c["te2"], c["tr2"][u]])
yobs = np.concatenate([np.full(len(vr) + len(c["te1"]), np.nan, np.float32), c["y"][u].astype(np.float32)])
n = len(vr)
def ev(P, tag):
    P = P.astype(np.float32) ** 2; P /= P.sum(1, keepdims=True)
    pred, mp, cf = soft_reserve(P, r1, r2, T, seen, yobs)
    e = (np.clip(pred[:n], 0, 10) - yy) ** 2; r = np.sqrt(e.mean()); ok = (mp[:n, 0] == ya) & (mp[:n, 1] == yb)
    print(f"{tag}: rmse {r:.4f} score {100 * (1 - r / 4.382900214041612):.2f} pair acc {ok.mean():.4f} share of sq err on wrong pairs {e[~ok].sum() / e.sum():.3f}", flush=True)
    return r
files = ["probs_s191_split_locfit2.npz", "probs_s151_split_locr6.npz", "probs_s9_split_c45local.npz", "probs_s0_split.npz", "probs_e2e_e2er4.npz", "probs_s10_split_c45wsl.npz"]
z = np.load(files[0]); hi, hid = z["hold_img"], z["hold_id"]
E = 0
for f in files:
    P = np.load(f)["P"]; print(f, "top1 %.4f" % (P[hi].argmax(1) == hid).mean(), flush=True)
    if f == files[0]: ev(P, "  single s191")
    E = E + P.astype(np.float32) / len(files)
np.save(S + "/ens6.npy", E.astype(np.float16)); np.savez(S + "/hold.npz", hi=hi, hid=hid)
print("ens6 top1 %.4f" % (E[hi].argmax(1) == hid).mean()); ev(E, "ens6")
rk = (E[hi] > E[hi, hid][:, None]).sum(1)  # rank of the truth
for k in (1, 2, 3, 5, 10, 20): print("truth in top-%d: %.4f" % (k, (rk < k).mean()))
for k in (2, 3, 5, 10, 1026):
    Q = E.copy(); m = (rk > 0) & (rk < k); j = hi[m]; top = Q[j].argmax(1); a, b = Q[j, top].copy(), Q[j, hid[m]].copy(); Q[j, top] = b; Q[j, hid[m]] = a
    ev(Q, f"oracle rerank top-{k} (swap truth with top-1; acc {((rk == 0) | m).mean():.4f})")
rs = np.random.RandomState(0); wrong = np.where(rk > 0)[0]
for fr in (0.25, 0.5):
    Q = E.copy(); m = rs.choice(wrong, int(fr * len(wrong)), replace=False); j = hi[m]; top = Q[j].argmax(1); a, b = Q[j, top].copy(), Q[j, hid[m]].copy(); Q[j, top] = b; Q[j, hid[m]] = a
    ev(Q, f"fix random {fr:.0%} of wrong images")
Q = E.copy(); Q[hi] = 1e-6; Q[hi, hid] = 1; ev(Q, "true ids on held images")
