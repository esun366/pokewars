# fingerprint the image source: how many distinct poses each species has, and what they look like
# clusters each id's images on classifier features, then averages each cluster after rough alignment
import sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, "src")
from classify_net import make_net, norm
dev = "cuda"
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
net = make_net(1026).to(dev); net.load_state_dict(torch.load("cls_s9_split_c45local.pt")); net.eval(); body = net[:-1]

def kmeans(X, k, it=30):
    C = X[torch.randperm(len(X))[:k]]
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        C = torch.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return a, ((X - C[a]) ** 2).sum(1).mean().item()

def align_mean(x):  # average after flipping each image to best match the first, and centring by darkness
    d = (x.median() - x).clamp(min=0)
    ref = d[0]; out = []
    for im in d:
        cands = [im, im.flip(-1)]
        out.append(max(cands, key=lambda v: (v * ref).sum().item()))
    return torch.stack(out).mean(0)

rows, report = [], []
rng = np.random.RandomState(0)
for a in rng.choice(np.arange(1, 1026), 12, replace=False):
    ix = lab_img[lab_id == a]
    x = imgs[ix].float().to(dev)[:, None]
    with torch.no_grad():
        f = F.normalize(body(norm(x.to(torch.uint8) if False else norm(imgs[ix].to(dev)[:, None]))).float(), dim=1)
    inertia = [kmeans(f, k)[1] for k in range(1, 7)]
    # elbow: the smallest k after which adding a cluster cuts inertia by less than 25%
    k = next((k for k in range(1, 6) if inertia[k] > 0.75 * inertia[k - 1]), 6)
    lab, _ = kmeans(f, k)
    sizes = sorted([(lab == j).sum().item() for j in range(k)], reverse=True)
    report.append(f"id {a}: {len(ix)} images, elbow k={k}, cluster sizes {sizes}, inertia {np.round(inertia, 3).tolist()}")
    tiles = [align_mean(x[lab == j][:, 0].cpu()) for j in range(k)]
    tiles = [(t / t.max().clamp(min=1e-6) * 255).byte().numpy() for t in tiles] + [np.zeros((32, 32), np.uint8)] * (6 - k)
    rows.append(np.concatenate(tiles, 1))
Image.fromarray(np.concatenate(rows, 0)).resize((6 * 32 * 3, 12 * 32 * 3), Image.NEAREST).save("pose_clusters.png")
print("\n".join(report))
