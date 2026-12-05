"""Antisymmetric rank-16 bilinear logit fit with BCE on y/10."""
import numpy as np, torch, torch.nn.functional as F


def fit(data_dir):
    d = np.load(f"{data_dir}/pairs.npz"); dev = "cuda" if torch.cuda.is_available() else "cpu"
    A, B = torch.tensor(d["a"], device=dev), torch.tensor(d["b"], device=dev)
    Y = torch.tensor(d["y"], device=dev, dtype=torch.float32)
    torch.manual_seed(0); n, dim, lam, steps = 1026, 16, 10.0, 4000
    s = torch.zeros(n, device=dev, requires_grad=True)
    U = (0.1 * torch.randn(n, dim, device=dev)).requires_grad_()
    V = (0.1 * torch.randn(n, dim, device=dev)).requires_grad_()
    k = torch.tensor(3.0, device=dev, requires_grad=True)
    opt = torch.optim.Adam([s, U, V, k], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def logits():
        M = U @ V.T
        return k * (s[:, None] - s[None, :] + M - M.T)

    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits()[A, B], Y / 10)
        (loss + lam * ((U ** 2).sum() + (V ** 2).sum()) / len(A)).backward()
        opt.step(); sched.step()
    with torch.no_grad():
        return (10 * torch.sigmoid(logits())).cpu().numpy()
