# held-out accuracy of a trained classifier under different test-time augmentation sets
# usage: tta_eval.py cls_weights.pt split.npz
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm
dev = "cuda"
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
held = np.isin(lab_img, np.load(sys.argv[2])["hold_img"]); hi, hy = lab_img[held], lab_id[held]
net = make_net(1026).to(dev); net.load_state_dict(torch.load(sys.argv[1])); net.eval()

def affine(x, deg, scale):
    a = torch.tensor(deg * np.pi / 180, device=dev); s = 1 / scale
    th = torch.tensor([[torch.cos(a) * s, -torch.sin(a) * s, 0], [torch.sin(a) * s, torch.cos(a) * s, 0]], device=dev)[None].expand(len(x), 2, 3)
    g = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x - 1.5, g, align_corners=False) + 1.5

def views(x, kind):
    flips = (x, x.flip(3))
    if kind == "small":  # small turns only, for models trained with limited rotation
        return [affine(v, a, 1.0) for v in flips for a in (0, -15, 15, -30, 30)] + [affine(v, 0, s) for v in flips for s in (0.9, 1.1)]
    if kind == "flip": return list(flips)
    base = [torch.rot90(v, r, dims=(2, 3)) for v in (x, x.flip(3)) for r in range(4)]
    if kind == 8: return base
    extra = [torch.rot90(affine(v, 45, 1.0), r, dims=(2, 3)) for v in (x, x.flip(3)) for r in range(4)]
    if kind == 16: return base + extra
    zoom = [affine(v, 0, s) for v in (x, x.flip(3)) for s in (0.9, 1.1)]
    return base + extra + zoom

with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for kind in ((sys.argv[3].split(',')) if len(sys.argv) > 3 else (8, 16, 24)):
        kind = int(kind) if str(kind).isdigit() else kind
        out = []
        for k in range(0, len(hi), 2048):
            x = norm(imgs[hi[k:k + 2048]].to(dev)[:, None])
            out.append(sum(F.softmax(net(v).float(), 1) for v in views(x, kind)).cpu())
        P = torch.cat(out)
        print(f"{kind} views: held-out acc {(P.argmax(1).numpy() == hy).mean():.4f}", flush=True)
