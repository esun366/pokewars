# cpu: penultimate-layer embeddings and probs (2 views: as given and mirrored) from cls_s51_split_r4split.pt for the
# held-out images plus a random pool of other images. usage: fable3_embed.py SCRATCH N_POOL
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from classify_net import make_net, norm
torch.set_num_threads(10); S, NPOOL = sys.argv[1], int(sys.argv[2])
c = np.load("cache.npz"); hold = np.load("split.npz")["hold_img"]; rs = np.random.RandomState(0)
other = np.setdiff1d(np.arange(len(c["imgs"])), hold); pool = np.sort(rs.choice(other, NPOOL, replace=False)); idx = np.concatenate([hold, pool])
net = make_net(1026, 1.5); net.load_state_dict(torch.load("cls_s51_split_r4split.pt", map_location="cpu")); net.eval().to(memory_format=torch.channels_last)
body, head = net[:-1], net[-1]; E, P = [], []; t0 = time.time()
with torch.no_grad():
    for k in range(0, len(idx), 500):
        x = norm(torch.tensor(c["imgs"][idx[k:k + 500]])[:, None]).to(memory_format=torch.channels_last)
        e1, e2 = body(x), body(x.flip(3)); E.append(((e1 + e2) / 2).half()); P.append(((head(e1).softmax(1) + head(e2).softmax(1)) / 2).half())
        if k in (500, 5000) or k % 20000 == 0: print(k, "%.0fs" % (time.time() - t0), flush=True)
np.savez(S + "/emb51.npz", idx=idx, nh=len(hold), E=torch.cat(E).numpy(), P=torch.cat(P).numpy()); print("saved", flush=True)
