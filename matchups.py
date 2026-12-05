"""Estimate unseen battle probabilities from partially observed identity matchups."""
import argparse
import numpy as np
import torch
from train_cnn import load_pixels
from train import ROOT, SEED, log


def split_rows(pairs):
    valid = np.random.default_rng(SEED).choice(len(pairs), 8000, replace=False)
    train = ~np.isin(pairs, np.unique(pairs[valid])).any(axis=1)
    return train, valid


def fit_probabilities(ids, y, rank, iterations=350, validation=None):
    torch.manual_seed(SEED + rank)
    n = 1025
    i, j = ids.T - 1
    target = torch.zeros(n, n)
    weights = torch.zeros_like(target)
    target[i,j] = torch.tensor(y / 10, dtype=torch.float32)
    target[j,i] = 1 - target[i,j]
    weights[i,j] = weights[j,i] = 1.
    # Ratings account for overall strength. The antisymmetric interaction allows
    # two similarly strong characters to perform differently against an opponent.
    u = torch.nn.Parameter(torch.randn(n, rank) * .12)
    v = torch.nn.Parameter(torch.randn(n, rank) * .12)
    rating = torch.nn.Parameter(torch.zeros(n, 1))
    opt = torch.optim.Adam([u, v, rating], lr=.055)
    loss_weight = weights / weights.sum()
    target_transform = torch.asin(2 * target.clamp(.00025,.99975) - 1)
    best = None
    for step in range(iterations):
        interaction = u @ v.T
        logits = interaction - interaction.T + rating - rating.T
        prob = torch.sigmoid(logits)
        # A smooth arcsine-square-root transform retains precision in close
        # battles and a gradient in near-certain ones.
        predicted_transform = 2 * torch.atan(torch.tanh(logits / 4))
        residual = predicted_transform - target_transform
        loss = ((residual.square() + .6 * (prob - target).square()) * loss_weight).sum()
        loss = loss + .0007 * (u.square().mean() + v.square().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == iterations * 2 // 3:
            opt.param_groups[0]['lr'] *= .35
        if (step + 1) % 50 == 0 or step + 1 == iterations:
            matrix = prob.detach().numpy() * 10
            if validation is not None:
                vi, vj, vy = validation
                rmse = np.mean((matrix[vi,vj] - vy)**2)**.5
                if best is None or rmse < best[0]:
                    best = rmse, matrix.copy()
                log(f"rank {rank} step {step+1}: known-ID validation RMSE {rmse:.5f}")
    return matrix if best is None else best[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranks", type=int, nargs="+", default=[12, 20, 32])
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, p, ids, y, _, _ = load_pixels()
    train, valid = split_rows(p)
    known = (ids >= 0).all(axis=1)
    use = known if args.full else train & known
    val = valid[known[valid]]
    target = None if args.full else (*((ids[val]-1).T), y[val])
    for rank in args.ranks:
        matrix = fit_probabilities(ids[use],y[use],rank,args.epochs,target)
        np.save(ROOT/'data'/f"battle-{'full' if args.full else 'val'}-{rank}.npy",matrix)
