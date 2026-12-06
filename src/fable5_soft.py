# soft pair reservation, a drop-in beside pipeline.run / pipeline.reserve:
#   pred, mp, conf = soft_reserve(P, rows1, rows2, T, seen, yobs=None, sigma=1.0, rounds=3)
# P: sharpened probs over all images (as pipeline.load_probs); rows1/rows2: image index per row for EVERY row that
# competes for pairs (test rows, unlabeled train rows, local val rows); seen: train-pair mask (labeled pairs only);
# yobs: per-row observed score, nan where unknown. each pair weight is multiplied by the chance that no other row
# owns that pair, prod over other rows of (1 - p_other(pair)), iterated. returns per-row prediction, top pair, confidence
import sys, numpy as np, torch
sys.path.insert(0, "src")
from predict import topk

def soft_reserve(P, rows1, rows2, T, seen, yobs=None, sigma=1.0, rounds=3, k=20, marginals=False):
    dev = T.device; v, i = topk(P, k); v, i = v.to(dev), i.to(dev); r1, r2 = torch.as_tensor(rows1), torch.as_tensor(rows2)
    J = v[r1][:, :, None] * v[r2][:, None, :]; A = i[r1][:, :, None].expand_as(J); B = i[r2][:, None, :].expand_as(J)
    key = A * 1026 + B; TA = T.flatten()[key]; W0 = J * (A < B) * ~seen.flatten()[key]
    if yobs is not None:
        yo = torch.as_tensor(yobs, dtype=torch.float32, device=dev)[:, None, None]
        W0 = W0 * torch.where(torch.isnan(yo), torch.ones_like(TA), torch.exp(-(TA - torch.nan_to_num(yo)) ** 2 / (2 * sigma ** 2)))
    def norm(w):  # rows left with no allowed pair fall back to the unconstrained weights
        t = w.sum((1, 2), keepdim=True); return torch.where(t > 1e-12, w / t.clamp(min=1e-30), J / J.sum((1, 2), keepdim=True))
    w = norm(W0)
    for _ in range(rounds):
        l1 = torch.log1p(-w.clamp(max=1 - 1e-4))
        tot = torch.zeros(1026 * 1026, device=dev).index_put_((key.flatten(),), l1.flatten(), accumulate=True)
        w = norm(W0 * torch.exp(tot[key] - l1))
    cf, m = w.flatten(1).max(1); mk = key.flatten(1).gather(1, m[:, None])[:, 0]
    out = (w * TA).sum((1, 2)).cpu().numpy(), torch.stack([mk // 1026, mk % 1026], 1).cpu().numpy(), cf.cpu().numpy()
    if marginals:  # per-row image marginals: (prob, id) of the best id for each side
        m1, j1 = w.sum(2).max(1); m2, j2 = w.sum(1).max(1)
        out += ((m1.cpu().numpy(), i[r1.to(dev)].gather(1, j1[:, None])[:, 0].cpu().numpy()), (m2.cpu().numpy(), i[r2.to(dev)].gather(1, j2[:, None])[:, 0].cpu().numpy()))
    return out

if __name__ == "__main__":  # check on the local split: fable5_soft.py SCRATCH

    c = np.load("cache.npz"); lab = c["id1"] >= 0; T = torch.tensor(np.load("T_split_hc.npy"), device="cuda"); vr = np.load("T_split_hc_valrows.npy"); u = ~lab
    ya, yb, yy = c["id1"][lab][vr], c["id2"][lab][vr], c["y"][lab][vr]
    P = np.load(sys.argv[1] + "/ens3_all.npy").astype(np.float32) ** 2; P /= P.sum(1, keepdims=True)
    r1 = np.concatenate([c["tr1"][lab][vr], c["te1"], c["tr1"][u]]); r2 = np.concatenate([c["tr2"][lab][vr], c["te2"], c["tr2"][u]])
    yobs = np.concatenate([np.full(len(vr) + len(c["te1"]), np.nan, np.float32), c["y"][u]])
    seen = torch.zeros(1026, 1026, dtype=torch.bool, device="cuda"); seen[c["id1"][lab], c["id2"][lab]] = True; seen[ya, yb] = False
    pred, mp, cf = soft_reserve(P, r1, r2, T, seen, yobs); r = np.sqrt(((np.clip(pred[:len(vr)], 0, 10) - yy) ** 2).mean())
    print("soft_reserve on the split: rmse %.4f score %.2f pair acc %.4f" % (r, 100 * (1 - r / 4.382900214041612), ((mp[:len(vr), 0] == ya) & (mp[:len(vr), 1] == yb)).mean()))
