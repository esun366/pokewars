# simulate the real test's pair-uniqueness lever locally: 80,000 virtual test rows (the 8,000 val rows plus
# 72,000 labeled rows shown through random held-out images of the same ids), train pairs covering 50.3% of
# a<b pairs, then exclude pairs claimed by OTHER test rows. rmse is reported on the 8,000 real val rows only
import sys, numpy as np, torch
torch.set_num_threads(4); S = sys.argv[1]
c = np.load("cache.npz"); lab = c["id1"] >= 0; a_all, b_all, y_all = c["id1"][lab], c["id2"][lab], c["y"][lab]
T = torch.tensor(np.load("T_split_realps.npy")); va = np.isin(np.where(lab)[0], np.load("split.npz")["test_rows"]); vr = np.where(va)[0]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; pos = np.full(len(c["imgs"]), -1); pos[hold] = np.arange(len(hold))
P = (H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3; P = P ** 2; P /= P.sum(1, keepdims=True)
v, i = torch.tensor(P[:, 1:]).topk(20, 1); i = i + 1
img_id = np.zeros(len(c["imgs"]), int); img_id[c["tr1"][lab]] = a_all; img_id[c["tr2"][lab]] = b_all; hid = img_id[hold]
rs = np.random.RandomState(0); byid = [np.where(hid == j)[0] for j in range(1026)]
ex = rs.choice(np.where(~va)[0], 72000, replace=False)
ra = np.concatenate([a_all[vr], a_all[ex]]); rb = np.concatenate([b_all[vr], b_all[ex]])
p1 = np.concatenate([pos[c["tr1"][lab][vr]], [rs.choice(byid[j]) for j in a_all[ex]]]); p2 = np.concatenate([pos[c["tr2"][lab][vr]], [rs.choice(byid[j]) for j in b_all[ex]]])
yy = y_all[vr]; nv = len(vr); N = len(ra)
tri = torch.triu(torch.ones(1026, 1026, dtype=torch.bool), 1); tri[0] = False
seen = torch.zeros(1026, 1026, dtype=torch.bool); seen[a_all, b_all] = True; ps = np.load("pseudo_pairs_split.npz"); seen[ps["a"], ps["b"]] = True; seen[ra, rb] = False
istest = torch.zeros_like(seen); istest[ra, rb] = True
free = (tri & ~seen & ~istest).nonzero(); need = int(0.503 * tri.sum()) - int((seen & tri).sum())
sel = free[torch.randperm(len(free), generator=torch.Generator().manual_seed(0))[:need]]; seen[sel[:, 0], sel[:, 1]] = True
print("train pairs cover %.3f of a<b pairs; test rows %d" % ((seen & tri).sum() / tri.sum(), N))
V1, I1, V2, I2 = v[p1], i[p1], v[p2], i[p2]; J = V1[:, :, None] * V2[:, None, :]; A = I1[:, :, None].expand_as(J); B = I2[:, None, :].expand_as(J)
TA = T[A, B]; base_ok = (A < B) & ~seen[A, B]
def post(allow):
    w = J * allow; tot = w.sum((1, 2), keepdim=True); return torch.where(tot > 1e-12, w / tot.clamp(min=1e-30), J / J.sum((1, 2), keepdim=True))
def rm(w): return float(np.sqrt((((w[:nv] * TA[:nv]).sum((1, 2)).clamp(0, 10).numpy() - yy) ** 2).mean()))
w0 = post(base_ok.float()); print("baseline (train pairs excluded only): rmse %.4f" % rm(w0))
tr_ = torch.tensor(ra)[:, None, None]; tb_ = torch.tensor(rb)[:, None, None]
print("oracle (all other test pairs excluded): rmse %.4f" % rm(post((base_ok & (~istest[A, B] | ((A == tr_) & (B == tb_)))).float())))
def claims(w, hard=None):
    C = torch.zeros(1026 * 1026); x = w if hard is None else w * (w.flatten(1).max(1).values > hard)[:, None, None] * (w == w.flatten(1).max(1).values[:, None, None])
    C.index_put_(((A * 1026 + B).flatten(),), x.flatten(), accumulate=True); return C.view(1026, 1026), x
for name, hard in [("hard, conf > 0.9", 0.9), ("hard, conf > 0.5", 0.5), ("soft", None)]:
    w = w0
    for it in range(4):
        C, x = claims(w, hard); other = (C[A, B] - x).clamp(0, 1); w = post(base_ok * (1 - other))
        print("  %s round %d: rmse %.4f | top pair right %.4f" % (name, it, rm(w), float(((A.flatten(1).gather(1, w.flatten(1).argmax(1)[:, None])[:, 0] == torch.tensor(ra)) & (B.flatten(1).gather(1, w.flatten(1).argmax(1)[:, None])[:, 0] == torch.tensor(rb)))[:nv].float().mean())))
