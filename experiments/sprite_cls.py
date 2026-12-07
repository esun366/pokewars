# identity classifier over real dex numbers: starts from synth.pt and trains on real labeled images
# (anon ids mapped to dex) mixed with unlimited synthetic renders of the real sprites
# usage: sprite_cls.py EPOCHS HOLD MAPPING [TRUST] [SETS]   HOLD = split.npz or a fraction;
# TRUST = npz of trusted dex; SETS = two (art and game sprites) or all (every downloaded variant)
# writes probs_sprite_<tag>.npz with P over anon ids, the format pipeline.py reads
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm, augment, tta_views
from sprites import load_sources, render, VARIANTS
torch.backends.cudnn.benchmark = True
dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
EPOCHS, HOLD, MAPPING = int(sys.argv[1]), sys.argv[2], sys.argv[3]
TRUST = sys.argv[4] if len(sys.argv) > 4 else ""
SETS = sys.argv[5] if len(sys.argv) > 5 else "all"

mp = np.load(MAPPING); anon2dex = np.zeros(1026, int); anon2dex[mp["anon"]] = mp["dex"]
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
if HOLD.endswith(".npz"):
    held = np.isin(lab_img, np.load(HOLD)["hold_img"]); TAG = "split"
else:
    held = np.random.rand(len(lab_img)) < float(HOLD); TAG = f"h{int(float(HOLD) * 100)}"
hold, trn = np.where(held)[0], np.where(~held)[0]
Xi = torch.tensor(lab_img[trn]); Xy = torch.tensor(anon2dex[lab_id[trn]] - 1, device=dev)

src, labels = load_sources(VARIANTS if SETS == "all" else ("art", "sprites"))
if TRUST:  # render only sprites whose dex the mapping is sure of, so a wrong match cannot fight the real labels
    ok = torch.tensor(np.isin(labels.cpu().numpy(), np.load(TRUST)["dex"] - 1), device=dev)
    src, labels = src[ok], labels[ok]
print("train real", len(Xi), "held", len(hold), "sprite sources", len(src), flush=True)

net = make_net(1025).to(dev).to(memory_format=torch.channels_last)
net.load_state_dict(torch.load("synth.pt"))
BS = 256; steps = EPOCHS * (len(Xi) // BS)
opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, total_steps=steps, pct_start=0.1)

def predict(ix):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), 2048):
            x = norm(imgs[ix[k:k + 2048]].to(dev)[:, None]).to(memory_format=torch.channels_last)
            views = tta_views(x)
            out.append((sum(F.softmax(net(v).float(), 1) for v in views) / len(views)).cpu())
    net.train(); P = torch.cat(out)
    Pa = torch.zeros(len(P), 1026); Pa[:, 1:] = P[:, anon2dex[1:] - 1]  # dex columns back to anon ids
    return Pa

for ep in range(EPOCHS):
    p = torch.randperm(len(Xi))
    for k in range(0, len(p) - BS + 1, BS):
        j = p[k:k + BS]
        xr = augment(norm(imgs[Xi[j]].to(dev)[:, None]))
        xs, ys = render(src, labels, BS, max_rot=np.pi)
        x = torch.cat([xr, norm(xs * 255)]).to(memory_format=torch.channels_last)
        y = torch.cat([Xy[j.to(dev)], ys])
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(net(x), y, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if (ep % 3 == 2 or ep == EPOCHS - 1) and len(hold):
        P = predict(lab_img[hold])
        print(f"ep {ep} loss {loss.item():.3f} held-out acc {(P.argmax(1).numpy() == lab_id[hold]).mean():.4f}", flush=True)

P = predict(np.arange(len(imgs))).half().numpy()
np.savez(f"probs_sprite_{SETS}_{TAG}.npz", P=P, hold_img=lab_img[hold], hold_id=lab_id[hold])
torch.save(net.state_dict(), f"sprite_{SETS}_{TAG}.pt")
print("saved", flush=True)
