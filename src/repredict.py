# reload a saved classifier and write probs for every image with the shared 24-view tta
# optional PROTO=1 also blends in nearest-prototype scores from penultimate features of labeled train images
# usage: repredict.py weights.pt out.npz [width] [split.npz]
import os, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm, tta_views
dev = "cuda"
W, OUT = sys.argv[1], sys.argv[2]
WIDTH = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
SPLIT = sys.argv[4] if len(sys.argv) > 4 else ""
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
net = make_net(1026, WIDTH).to(dev); net.load_state_dict(torch.load(W)); net.eval()
body, head = net[:-1], net[-1]  # features before the last linear layer

def run(ix, feats=False):
    P, Fs = [], []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), int(os.environ.get("BS", 2048))):  # BS: smaller batches for a shared gpu
            x = norm(imgs[ix[k:k + int(os.environ.get("BS", 2048))]].to(dev)[:, None])
            f = [body(v).float() for v in tta_views(x, os.environ.get("TTA", "full"))]
            P.append((sum(F.softmax(head(z), 1) for z in f) / len(f)).cpu())
            if feats: Fs.append(F.normalize(sum(f) / len(f), dim=1).cpu())
    return torch.cat(P), (torch.cat(Fs) if feats else None)

if os.environ.get("PROTO"):
    img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
    lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
    held = np.isin(lab_img, np.load(SPLIT)["hold_img"]) if SPLIT else np.zeros(len(lab_img), bool)
    _, Ft = run(lab_img[~held], feats=True)
    proto = torch.zeros(1026, Ft.shape[1]).index_add_(0, torch.tensor(lab_id[~held]), Ft)
    proto = F.normalize(proto, dim=1)
    hi, hy = lab_img[held], lab_id[held]
    Ph, Fh = run(hi, feats=True)
    sim = Fh @ proto.T
    for t in (0.02, 0.05, 0.1):
        Q = F.softmax(sim / t, 1)
        for a in (0.0, 0.3, 0.5):
            mix = (1 - a) * Ph + a * Q
            print(f"proto temp {t} weight {a}: held-out acc {(mix.argmax(1).numpy() == hy).mean():.4f}", flush=True)
    sys.exit(0)

P, _ = run(np.arange(len(imgs)))
np.savez(OUT, P=P.half().numpy())
print("saved", OUT, flush=True)
