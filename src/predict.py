# pair posterior over the top-k identities of each image, with the dataset's rules:
# first id < second id, and no ordered pair repeats across train and test
import numpy as np, torch
dev = "cuda"

def topk(P, k=20):
    P = torch.tensor(P[:, 1:].astype(np.float32))  # column 0 is unused (ids start at 1)
    v, i = P.topk(k, 1); return v, i + 1

def pair_posterior(v1, i1, v2, i2, seen, temp=1.0, own=None):
    # v*, i*: (n, k) probs and ids for each side; seen: (1026, 1026) bool torch on dev
    # returns joint weights (n, k, k) normalised over allowed pairs, plus the id grids
    v1, i1, v2, i2 = (x.to(dev) for x in (v1, i1, v2, i2))
    j = (v1[:, :, None] * v2[:, None, :]) ** (1 / temp)
    A, B = i1[:, :, None].expand_as(j), i2[:, None, :].expand_as(j)
    ok = (A < B) & ~seen[A, B]
    if own is not None:  # (n, 2) pair this row itself reserved: the seen mask holds it, but it stays allowed here
        own = own.to(dev); ok = ok | ((A == own[:, :1, None]) & (B == own[:, 1:, None]))
    w = j * ok
    tot = w.sum((1, 2), keepdim=True)
    empty = tot <= 1e-12
    if empty.any():
        print(f"warning: {int(empty.sum())} rows have no allowed pair in the top-k; using unconstrained weights", flush=True)
    w = torch.where(empty, j / j.sum((1, 2), keepdim=True), w / tot.clamp(min=1e-30))
    return w, A, B

def expected_score(w, A, B, T):
    return (w * T[A, B]).sum((1, 2))
