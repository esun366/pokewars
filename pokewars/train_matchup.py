import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pokewars_sol.eval_harness import CACHE, eval_matchup_matrix, log_experiment

os.makedirs("pokewars_sol/artifacts", exist_ok=True)


class MatchupNet(nn.Module):
    def __init__(self, n_classes=1025, dim=64, mlp_hidden=128, dropout=0.15, use_mlp=True):
        super().__init__()
        self.n_classes = n_classes
        self.use_mlp = use_mlp
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.u = nn.Embedding(n_classes, dim)
        self.v = nn.Embedding(n_classes, dim)
        nn.init.normal_(self.u.weight, std=0.1)
        nn.init.normal_(self.v.weight, std=0.1)

        if use_mlp:
            self.emb = nn.Embedding(n_classes, dim)
            nn.init.normal_(self.emb.weight, std=0.1)
            self.drop = nn.Dropout(dropout)
            self.mlp = nn.Sequential(
                nn.Linear(dim * 3, mlp_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, mlp_hidden // 2),
                nn.SiLU(),
                nn.Linear(mlp_hidden // 2, 1),
            )

    def score_logits(self, i, j):
        s = (self.bias[i] - self.bias[j]) + (
            (self.u(i) * self.v(j)).sum(dim=-1) - (self.v(i) * self.u(j)).sum(dim=-1)
        )
        if self.use_mlp:
            ei = self.drop(self.emb(i))
            ej = self.drop(self.emb(j))
            f_ij = torch.cat([ei, ej, ei * ej], dim=-1)
            f_ji = torch.cat([ej, ei, ej * ei], dim=-1)
            s = s + (self.mlp(f_ij) - self.mlp(f_ji)).squeeze(-1)
        return s

    def forward(self, i, j):
        return 10.0 * torch.sigmoid(self.score_logits(i, j))

    @torch.no_grad()
    def full_matrix(self, device):
        self.eval()
        n = self.n_classes
        idx = torch.arange(n, device=device)
        b = self.bias
        u = self.u.weight
        v = self.v.weight
        S = (b[:, None] - b[None, :]) + (u @ v.T - v @ u.T)
        if self.use_mlp:
            e = self.emb.weight
            # Compute row-by-row in chunks to stay tiny in memory
            M_mlp = torch.empty((n, n), device=device, dtype=torch.float32)
            chunk = 64
            for r0 in range(0, n, chunk):
                r1 = min(r0 + chunk, n)
                ei = e[r0:r1].unsqueeze(1).expand(r1 - r0, n, -1)
                ej = e.unsqueeze(0).expand(r1 - r0, n, -1)
                feat = torch.cat([ei, ej, ei * ej], dim=-1).reshape(-1, e.shape[1] * 3)
                M_mlp[r0:r1] = self.mlp(feat).reshape(r1 - r0, n)
            S = S + (M_mlp - M_mlp.T)
        M = 10.0 * torch.sigmoid(S)
        M.fill_diagonal_(5.0)
        return M.cpu().numpy()


def train_matchup(
    name="matchup_v1",
    dim=64,
    mlp_hidden=128,
    dropout=0.15,
    use_mlp=True,
    lr=3e-3,
    weight_decay=1e-2,
    epochs=40,
    batch_size=4096,
    bce_weight=0.2,
    seed=42,
    train_frac=1.0,
    full_data=False,
):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    if full_data:
        tr_idx = np.arange(len(split["lab_pair_y"]))
    else:
        tr_idx = split["train_pair_idx"]
        if train_frac < 1.0:
            rng = np.random.default_rng(seed)
            tr_idx = rng.choice(tr_idx, size=int(len(tr_idx) * train_frac), replace=False)

    p1 = torch.tensor(split["lab_pair_pid1"][tr_idx], dtype=torch.long, device=device)
    p2 = torch.tensor(split["lab_pair_pid2"][tr_idx], dtype=torch.long, device=device)
    y = torch.tensor(split["lab_pair_y"][tr_idx], dtype=torch.float32, device=device)
    y_prob = y * 0.1

    vp = split["dev_pair_idx"]
    vp1 = torch.tensor(split["lab_pair_pid1"][vp], dtype=torch.long, device=device)
    vp2 = torch.tensor(split["lab_pair_pid2"][vp], dtype=torch.long, device=device)
    vy = torch.tensor(split["lab_pair_y"][vp], dtype=torch.float32, device=device)

    model = MatchupNet(
        n_classes=1025, dim=dim, mlp_hidden=mlp_hidden, dropout=dropout, use_mlp=use_mlp
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    n_tr = len(p1)
    best_rmse = 1e9
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            logits = model.score_logits(p1[idx], p2[idx])
            pred = 10.0 * torch.sigmoid(logits)
            loss = F.mse_loss(pred, y[idx])
            if bce_weight > 0:
                loss = loss + bce_weight * F.binary_cross_entropy_with_logits(logits, y_prob[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if not full_data and (ep % 5 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                vpred = model(vp1, vp2)
                vrmse = float(torch.sqrt(F.mse_loss(vpred, vy)).item())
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
            "matchup",
            name,
            metrics,
            notes=f"dim={dim}, mlp={use_mlp}({mlp_hidden}), drop={dropout}, wd={weight_decay}, bce={bce_weight}, frac={train_frac}",
        )
    else:
        print(f"Trained full-data matchup model {name} in {dt:.2f}s -> {out_path}")
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="matchup_v1")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--mlp_hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--no_mlp", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--bce", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--full_data", action="store_true")
    args = ap.parse_args()
    train_matchup(
        name=args.name,
        dim=args.dim,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
        use_mlp=not args.no_mlp,
        lr=args.lr,
        weight_decay=args.wd,
        epochs=args.epochs,
        batch_size=args.batch_size,
        bce_weight=args.bce,
        seed=args.seed,
        train_frac=args.train_frac,
        full_data=args.full_data,
    )
