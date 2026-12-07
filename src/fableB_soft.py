# cpu harness for the local end-to-end score: soft pair reservation (as src/fable5_soft.py) on top-k (value, id) arrays
# so variants of the image probs can be swapped in cheaply. import: from fableB_soft import *
import numpy as np, torch
torch.set_num_threads(10)
c = np.load("cache.npz"); lab = c["id1"] >= 0; u = ~lab
T = torch.tensor(np.load("T_split_hc.npy")).float(); vr = np.load("T_split_hc_valrows.npy")
ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]; n = len(vr)
seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ya, yb] = False
r1 = torch.tensor(np.concatenate([c["tr1"][lab][vr], c["te1"], c["tr1"][u]])).long(); r2 = torch.tensor(np.concatenate([c["tr2"][lab][vr], c["te2"], c["tr2"][u]])).long()
yobs = torch.tensor(np.concatenate([np.full(n + len(c["te1"]), np.nan, np.float32), c["y"][u].astype(np.float32)]))
_z = np.load("probs_s191_split_locfit2.npz"); hi, hid = _z["hold_img"], _z["hold_id"]
FILES6 = ["probs_s191_split_locfit2.npz", "probs_s151_split_locr6.npz", "probs_s9_split_c45local.npz", "probs_s0_split.npz", "probs_e2e_e2er4.npz", "probs_s10_split_c45wsl.npz"]

def topk(P, sharp=2.0, k=20):
    # P: (images, 1026) probs; returns sharpened, renormalised top-k values and ids (column 0 unused)
    P = torch.as_tensor(np.asarray(P, dtype=np.float32))[:, 1:] ** sharp; P /= P.sum(1, keepdim=True); v, i = P.topk(k, 1); return v, i + 1

def soft(v, i, rounds=3, sigma=1.0, full=False):
    J = v[r1][:, :, None] * v[r2][:, None, :]; A = i[r1][:, :, None].expand_as(J); B = i[r2][:, None, :].expand_as(J)
    key = A * 1026 + B; TA = T.flatten()[key]; W0 = J * (A < B) * ~seen.flatten()[key]
    yo = yobs[:, None, None]; W0 = W0 * torch.where(torch.isnan(yo), torch.ones_like(TA), torch.exp(-(TA - torch.nan_to_num(yo)) ** 2 / (2 * sigma ** 2)))
    def norm(w):
        t = w.sum((1, 2), keepdim=True); return torch.where(t > 1e-12, w / t.clamp(min=1e-30), J / J.sum((1, 2), keepdim=True))
    w = norm(W0)
    for _ in range(rounds):
        l1 = torch.log1p(-w.clamp(max=1 - 1e-4))
        tot = torch.zeros(1026 * 1026).index_put_((key.flatten(),), l1.flatten(), accumulate=True)
        w = norm(W0 * torch.exp(tot[key] - l1))
    cf, m = w.flatten(1).max(1); mk = key.flatten(1).gather(1, m[:, None])[:, 0]
    pred = (w * TA).sum((1, 2)).numpy(); mp = torch.stack([mk // 1026, mk % 1026], 1).numpy()
    return (pred, mp, cf.numpy(), w, key, TA) if full else (pred, mp, cf.numpy())

def score(pred, mp=None, tag=None):
    e = (np.clip(pred[:n], 0, 10) - yy) ** 2; r = np.sqrt(e.mean()); sc = 100 * (1 - r / 4.382900214041612)
    if tag is not None:
        ok = (mp[:n, 0] == ya) & (mp[:n, 1] == yb)
        print(f"{tag}: rmse {r:.4f} score {sc:.2f} pair acc {ok.mean():.4f}", flush=True)
    return sc, e

def boot(e_ref, e_new, reps=1000):
    rs = np.random.RandomState(0); d = []
    for _ in range(reps):
        ix = rs.randint(0, n, n); d.append(100 * (np.sqrt(e_ref[ix].mean()) - np.sqrt(e_new[ix].mean())) / 4.382900214041612)
    return np.mean(d), np.quantile(d, .025), np.quantile(d, .975)
