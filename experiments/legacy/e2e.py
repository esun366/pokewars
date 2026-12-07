# end-to-end fine-tune: train the classifier so that p(img1)^T T p(img2) reproduces each row's battle score,
# on every training row (labeled or not), plus the usual identity loss on labeled images
# usage: e2e.py INIT.pt T.npy EPOCHS NAME [split.npz]   (with split.npz its test rows are left out)
import os, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm, augment, tta_views
dev = "cuda"; torch.manual_seed(0)
INIT, TPATH, EPOCHS, NAME = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
SPLIT = sys.argv[5] if len(sys.argv) > 5 else ""
WIDTH, LR, LAM = float(os.environ.get("WIDTH", 1.0)), float(os.environ.get("LR", 0.02)), float(os.environ.get("LAM", 1.0))
ROT = float(os.environ.get("ROT", 45))

c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]).to(dev)
r1, r2, y = c["tr1"], c["tr2"], c["y"].astype(np.float32)
id1, id2 = c["id1"], c["id2"]
rows = np.arange(len(y))
hold_img = np.array([], int)
if SPLIT:
    sp = np.load(SPLIT); rows = np.setdiff1d(rows, sp["test_rows"]); hold_img = sp["hold_img"]
    # rows sharing an image with a test row would leak that image's identity through the score
    rows = rows[~(np.isin(r1[rows], hold_img) | np.isin(r2[rows], hold_img))]
print("training rows", len(rows), "labeled", (id1[rows] >= 0).sum(), flush=True)
R1, R2, Y = (torch.tensor(v[rows], device=dev) for v in (r1, r2, y))
I1, I2 = torch.tensor(id1[rows], device=dev), torch.tensor(id2[rows], device=dev)
T = torch.tensor(np.load(TPATH), device=dev).float() / 10

net = make_net(1026, WIDTH).to(dev).to(memory_format=torch.channels_last)
net.load_state_dict(torch.load(INIT))
BS = 256; steps = EPOCHS * (len(rows) // BS)
opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)

def predict(ix):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), 4096):
            x = norm(imgs[ix[k:k + 4096]][:, None]).to(memory_format=torch.channels_last)
            views = tta_views(x, "small" if ROT <= 60 else "full")
            out.append((sum(F.softmax(net(v).float(), 1) for v in views) / len(views)).cpu())
    net.train(); return torch.cat(out)

lab_hold = None
if SPLIT:
    img_ids = np.concatenate([r1, r2]); ids = np.concatenate([id1, id2]); m = ids >= 0
    li, lid = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
    keep = np.isin(li, hold_img); lab_hold = (li[keep], lid[keep])

for ep in range(EPOCHS):
    p = torch.randperm(len(rows), device=dev)
    for k in range(0, len(p) - BS + 1, BS):
        j = p[k:k + BS]
        x = augment(norm(imgs[torch.cat([R1[j], R2[j]])][:, None]), ROT, 0.08, False, False).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            logits = net(x).float()
        lp = F.log_softmax(logits, 1); pr = lp.exp()
        p1, p2 = pr[:BS], pr[BS:]
        pred = ((p1 @ T) * p2).sum(1).clamp(1e-4, 1 - 1e-4)
        loss = F.binary_cross_entropy(pred, Y[j] / 10)
        ids_all = torch.cat([I1[j], I2[j]]); lab = ids_all >= 0
        if lab.any(): loss = loss + LAM * F.nll_loss(lp[lab], ids_all[lab])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    msg = f"ep {ep} loss {loss.item():.3f}"
    if lab_hold is not None:
        P = predict(lab_hold[0]); msg += f" held-out acc {(P.argmax(1).numpy() == lab_hold[1]).mean():.4f}"
    print(msg, flush=True)

P = predict(np.arange(len(imgs))).half().numpy()
np.savez(f"probs_e2e_{NAME}.npz", P=P); torch.save(net.state_dict(), f"e2e_{NAME}.pt"); print("saved", flush=True)
