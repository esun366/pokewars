# image -> identity classifier; writes held-out accuracy and probs for every cached image
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.backends.cudnn.benchmark = True
dev = "cuda"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
HOLD = sys.argv[3] if len(sys.argv) > 3 else "0.05"  # a fraction of labeled images, or split.npz (its hold_img)
extra = sys.argv[4] if len(sys.argv) > 4 else ""  # optional npz of pseudo labels (img, id)
torch.manual_seed(SEED); np.random.seed(SEED)

c = np.load("cache.npz")
imgs = torch.tensor(c["imgs"])
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]])
m = ids >= 0
lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
if HOLD.endswith(".npz"):
    held = np.isin(lab_img, np.load(HOLD)["hold_img"]); hold, trn = np.where(held)[0], np.where(~held)[0]
    TAG = "split"
else:
    perm = np.random.permutation(len(lab_img)); nh = int(float(HOLD) * len(lab_img))
    hold, trn = perm[:nh], perm[nh:]; TAG = f"h{int(float(HOLD) * 100)}"
nh = len(hold)
X_img, X_id = lab_img[trn], lab_id[trn]
if extra:
    e = np.load(extra); X_img = np.concatenate([X_img, e["img"]]); X_id = np.concatenate([X_id, e["id"]])
print("train imgs", len(X_img), "held out", nh, flush=True)

sys.path.insert(0, "src")
from classify_net import make_net
net = make_net(1026).to(dev).to(memory_format=torch.channels_last)

def norm(x): return (x.float() / 255 - 0.65) / 0.22
def augment(x):
    n = len(x)
    ang = (torch.rand(n, device=dev) * 2 - 1) * np.pi / 4
    sc = torch.exp((torch.rand(n, device=dev) * 2 - 1) * 0.25)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.stack([torch.stack([cos * flip, -sin, (torch.rand(n, device=dev) - .5) * .3], 1),
                      torch.stack([sin * flip, cos, (torch.rand(n, device=dev) - .5) * .3], 1)], 1)
    g = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x - 1.5, g, padding_mode="zeros", align_corners=False) + 1.5  # pad with background-ish value
    x = x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=dev)) + 0.3 * torch.randn(n, 1, 1, 1, device=dev)
    return x + 0.3 * torch.rand(n, 1, 1, 1, device=dev) * torch.randn_like(x)

BS = 512
steps = EPOCHS * (len(X_img) // BS)
opt = torch.optim.SGD(net.parameters(), lr=0.2, momentum=0.9, nesterov=True, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.2, total_steps=steps, pct_start=0.15)
scaler = torch.amp.GradScaler()
Xi, Xy = torch.tensor(X_img), torch.tensor(X_id, device=dev)

def predict(ix):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), 4096):
            x = norm(imgs[ix[k:k + 4096]].to(dev)[:, None]).to(memory_format=torch.channels_last)
            out.append(((F.softmax(net(x).float(), 1) + F.softmax(net(x.flip(3)).float(), 1)) / 2).cpu())
    net.train(); return torch.cat(out)

for ep in range(EPOCHS):
    p = torch.randperm(len(Xi))
    for k in range(0, len(p) - BS + 1, BS):
        j = p[k:k + BS]
        x = augment(norm(imgs[Xi[j]].to(dev, non_blocking=True)[:, None])).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(net(x), Xy[j.to(dev)], label_smoothing=0.1)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if ep % 5 == 4 or ep == EPOCHS - 1:
        msg = f"ep {ep} loss {loss.item():.3f}"
        if nh:
            P = predict(lab_img[hold]); acc = (P.argmax(1).numpy() == lab_id[hold]).mean()
            msg += f" held-out acc {acc:.4f} mean maxprob {P.max(1).values.mean():.4f}"
        print(msg, flush=True)

P = predict(np.arange(len(imgs))).half().numpy()
np.savez(f"probs_s{SEED}_{TAG}.npz", P=P, hold_img=lab_img[hold], hold_id=lab_id[hold])
torch.save(net.state_dict(), f"cls_s{SEED}_{TAG}.pt")
print("saved", flush=True)
