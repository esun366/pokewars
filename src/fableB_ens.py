# ensemble pooling on the existing local probs files, end to end: arithmetic vs geometric mean, a 7th member, leave-one-out
# usage: fableB_ens.py SCRATCH
import sys, numpy as np, torch
sys.path.insert(0, "src")
from fableB_soft import *
S = sys.argv[1]
def run(P, tag, sharps=(2.0,)):
    out = None
    for sh in sharps:
        v, i = topk(P, sh); p, mp, cf = soft(v, i); s, e = score(p, mp, f"{tag} | top-1 {(P[hi].argmax(1) == hid).mean():.4f} sharp {sh}")
        if out is None or s > out[0]: out = (s, e)
    return out
A = np.zeros((389600, 1026), np.float32); G = np.zeros((389600, 1026), np.float32)
for f in FILES6:
    P = np.load(f)["P"].astype(np.float32); A += P / 6; G += np.log(np.maximum(P, 1e-4)) / 6
s0, e0 = run(A, "arithmetic mean of 6")
G = np.exp(G); G /= G.sum(1, keepdims=True); s, e = run(G, "geometric mean of 6 (floor 1e-4)", (1.0, 1.5, 2.0, 3.0)); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
M = np.sqrt(A * G); M /= M.sum(1, keepdims=True); s, e = run(M, "sqrt(arithmetic * geometric)", (1.5, 2.0, 2.5)); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e)); del G, M
for f in FILES6:
    P = np.load(f)["P"].astype(np.float32); s, e = run((A * 6 - P) / 5, "without " + f); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
    s, e = run((A * 6 + P) / 7, "double weight " + f); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
P = np.load("probs_s192_split_locfit2b.npz")["P"].astype(np.float32); s, e = run((A * 6 + P) / 7, "6 + s192"); print("  gain %.2f, 95%% interval %.2f to %.2f" % boot(e0, e))
