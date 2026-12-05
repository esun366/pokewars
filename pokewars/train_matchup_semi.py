import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from pokewars_sol.eval_harness import CACHE, eval_matchup_matrix, log_experiment
from pokewars_sol.train_matchup import MatchupNet


def extract_topk_probs(logits, temp=1.0, k=5):
    z = logits.astype(np.float32) / float(temp)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    probs = e / e.sum(axis=1, keepdims=True)
    idx = np.argpartition(probs, -k, axis=1)[:, -k:]
    vals = np.take_along_axis(probs, idx, axis=1)
    # Normalize top-k probs and keep total top-k mass as confidence weight
    mass = vals.sum(axis=1)
    vals = vals / np.clip(mass[:, None], 1e-8, None)
    return idx.astype(np.int64), vals.astype(np.float32), mass.astype(np.float32)


def train_matchup_semi(
    name="matchup_semi_v1",
    unlab_logits_path="pokewars_sol/artifacts/unlab_logits.npy",
    temp=0.7,
    topk=5,
    unlab_weight=1.0,
    dim=192,
    lr=1e-2,
    wd=5e-3,
    epochs=500,
    batch_size=4096,
    seed=42,
    full_data=False,
):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    tr_idx = np.arange(len(split["lab_pair_y"])) if full_data else split["train_pair_idx"]

    p1 = torch.tensor(split["lab_pair_pid1"][tr_idx], dtype=torch.long, device=device)
    p2 = torch.tensor(split["lab_pair_pid2"][tr_idx], dtype=torch.long, device=device)
    y = torch.tensor(split["lab_pair_y"][tr_idx], dtype=torch.float32, device=device)

    vp = split["dev_pair_idx"]
    vp1 = torch.tensor(split["lab_pair_pid1"][vp], dtype=torch.long, device=device)
    vp2 = torch.tensor(split["lab_pair_pid2"][vp], dtype=torch.long, device=device)
    vy = torch.tensor(split["lab_pair_y"][vp], dtype=torch.float32, device=device)

    unlab_logits = np.load(unlab_logits_path)
    uk_idx, uk_val, uk_mass = extract_topk_probs(unlab_logits, temp=temp, k=topk)

    u_im1 = split["unlab_pair_img1"]
    u_im2 = split["unlab_pair_img2"]
    u_i1 = torch.tensor(uk_idx[u_im1], dtype=torch.long, device=device)
    u_w1 = torch.tensor(uk_val[u_im1], dtype=torch.float32, device=device)
    u_i2 = torch.tensor(uk_idx[u_im2], dtype=torch.long, device=device)
    u_w2 = torch.tensor(uk_val[u_im2], dtype=torch.float32, device=device)
    u_conf = torch.tensor(uk_mass[u_im1] * uk_mass[u_im2], dtype=torch.float32, device=device)
    u_y = torch.tensor(split["unlab_pair_y"], dtype=torch.float32, device=device)

    model = MatchupNet(n_classes=1025, dim=dim, use_mlp=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    n_lab = len(p1)
    n_unlab = len(u_y)
    u_bs = max(1024, int(batch_size * (n_unlab / n_lab)))

    best_rmse = 1e9
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm_l = torch.randperm(n_lab, device=device)
        perm_u = torch.randperm(n_unlab, device=device)
        n_steps = (n_lab + batch_size - 1) // batch_size

        for step in range(n_steps):
            li = perm_l[step * batch_size : (step + 1) * batch_size]
            pred_l = model(p1[li], p2[li])
            loss_l = F.mse_loss(pred_l, y[li])

            us = (step * u_bs) % n_unlab
            ui = perm_u[us : min(us + u_bs, n_unlab)]
            # Soft expected prediction over top-k x top-k pairs: (B, K, K)
            i1k = u_i1[ui]  # (B, K)
            i2k = u_i2[ui]  # (B, K)
            b1 = model.bias[i1k].unsqueeze(2) - model.bias[i2k].unsqueeze(1)
            u1 = model.u(i1k)  # (B, K, D)
            v1 = model.v(i1k)
            u2 = model.u(i2k)
            v2 = model.v(i2k)
            s_kk = b1 + torch.bmm(u1, v2.transpose(1, 2)) - torch.bmm(v1, u2.transpose(1, 2))
            m_kk = 10.0 * torch.sigmoid(s_kk)
            w_kk = u_w1[ui].unsqueeze(2) * u_w2[ui].unsqueeze(1)
            pred_u = (m_kk * w_kk).sum(dim=(1, 2))
            loss_u = ((pred_u - u_y[ui]) ** 2 * u_conf[ui]).mean()

            loss = loss_l + unlab_weight * loss_u
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if not full_data and (ep % 10 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                vrmse = float(torch.sqrt(F.mse_loss(model(vp1, vp2), vy)).item())
            if vrmse < best_rmse:
                best_rmse = vrmse
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    M = model.full_matrix(device)
    dt = time.time() - t0
    out_path = f"pokewars_sol/artifacts/{name}.npy"
    np.save(out_path, M)

    if not full_data:
        metrics = eval_matchup_matrix(M, which="dev", split=split)
        metrics["best_ep"] = best_ep
        metrics["time_s"] = round(dt, 2)
        log_experiment(
            "matchup_semi",
            name,
            metrics,
            notes=f"dim={dim}, wd={wd}, uw={unlab_weight}, topk={topk}, temp={temp}",
        )
    else:
        print(f"Trained full-data semi matchup {name} in {dt:.2f}s -> {out_path}")
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="matchup_semi_v1")
    ap.add_argument("--unlab_logits", required=True)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--unlab_weight", type=float, default=0.8)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=5e-3)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full_data", action="store_true")
    args = ap.parse_args()
    train_matchup_semi(
        name=args.name,
        unlab_logits_path=args.unlab_logits,
        temp=args.temp,
        topk=args.topk,
        unlab_weight=args.unlab_weight,
        dim=args.dim,
        lr=args.lr,
        wd=args.wd,
        epochs=args.epochs,
        seed=args.seed,
        full_data=args.full_data,
    )
