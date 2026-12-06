# where does local-test error come from: rows whose most likely pair is right vs wrong
# usage: err_split.py T_val.npy probs.npz
import sys, numpy as np, torch
sys.path.insert(0, "src")
from predict import topk, pair_posterior, expected_score, dev
c = np.load("cache.npz"); lab = c["id1"] >= 0
T = torch.tensor(np.load(sys.argv[1]), device=dev); vr = np.load(sys.argv[1].replace(".npy", "_valrows.npy"))
L1, L2 = c["tr1"][lab][vr], c["tr2"][lab][vr]; ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
P = np.load(sys.argv[2])["P"].astype(np.float32); P = P ** 2; P /= P.sum(1, keepdims=True)
seen = torch.zeros(1026, 1026, dtype=torch.bool, device=dev); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ya, yb] = False
v, i = topk(P)
w, A, B = pair_posterior(v[L1], i[L1], v[L2], i[L2], seen)
pred = expected_score(w, A, B, T).clamp(0, 10).cpu().numpy()
m = w.flatten(1).argmax(1)
ma = A.flatten(1).gather(1, m[:, None])[:, 0].cpu().numpy(); mb = B.flatten(1).gather(1, m[:, None])[:, 0].cpu().numpy()
ok = (ma == ya) & (mb == yb); err = pred - yy
print(f"pair right {ok.mean():.3f}: rmse {np.sqrt((err[ok]**2).mean()):.3f} | pair wrong: rmse {np.sqrt((err[~ok]**2).mean()):.3f}")
print(f"share of total squared error from wrong pairs: {(err[~ok]**2).sum() / (err**2).sum():.3f}")
t_true = T[ya, yb].cpu().numpy(); t_map = T[ma, mb].cpu().numpy()
print(f"on wrong pairs, |T(true) - T(guessed)| median {np.median(np.abs(t_true - t_map)[~ok]):.2f}, mean {np.abs(t_true - t_map)[~ok].mean():.2f}")
print(f"wrong pairs with only one side wrong: {(((ma == ya) | (mb == yb)) & ~ok).sum()} of {(~ok).sum()}")
print(f"true pair inside the top-20 x top-20 grid: {((A == torch.tensor(ya, device=dev)[:, None, None]) & (B == torch.tensor(yb, device=dev)[:, None, None])).flatten(1).any(1).float().mean().item():.3f}")
