# classify.py plus RENDER=lv (the level renderer of fable10_render.py) and OPT=adamw; everything else is unchanged
# image -> identity classifier; writes held-out accuracy and probs for every cached image
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.backends.cudnn.benchmark = True
dev = "cuda"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
HOLD = sys.argv[3] if len(sys.argv) > 3 else "0.05"  # a fraction of labeled images, or split.npz (its hold_img)
extra = sys.argv[4] if len(sys.argv) > 4 else ""  # optional npz of pseudo labels (img, id)
torch.manual_seed(SEED); np.random.seed(SEED)
import os
# sweep knobs, all optional: augmentation, label smoothing, width, dropout, learning rate, batch size,
# NAME (output tag) and SWEEP=1 (report accuracy only, skip writing probs for every image)
E = lambda k, d: type(d)(os.environ.get(k, d))
ROT, SCALE, PHOTO, NOISE = E("ROT", 180.0), E("SCALE", 0.25), E("PHOTO", 1), E("NOISE", 1)
FLIP = E("FLIP", 0.5)  # chance of a mirror flip in training
LS, WIDTH, DROP, LR, BS = E("LS", 0.1), E("WIDTH", 1.0), E("DROP", 0.2), E("LR", 0.2), E("BS", 512)
NAME, SWEEP = os.environ.get("NAME", ""), E("SWEEP", 0)
EMA = E("EMA", 0.0)  # running average of weights for prediction, e.g. 0.999; 0 is off
SOFT = os.environ.get("SOFT", "")  # teacher probs npz: distill on every non-held image, labeled ones keep their true label
SYNTH = os.environ.get("SYNTH", "")  # masks.npz: add an equal number of rendered silhouettes to every batch
print("config", dict(ROT=ROT, SCALE=SCALE, PHOTO=PHOTO, NOISE=NOISE, LS=LS, WIDTH=WIDTH, DROP=DROP, LR=LR, BS=BS, EPOCHS=EPOCHS), flush=True)

c = np.load("cache.npz")
imgs = torch.tensor(c["imgs"]).to(dev)  # the whole cache is ~400 MB; keeping it on the gpu removes the cpu bottleneck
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
Tgt = None
if SOFT:
    # soft targets for every image except the held-out ones; labeled training images get one-hot true labels
    Tgt = torch.tensor(np.load(SOFT)["P"], device=dev).half()
    Tgt = Tgt / Tgt.sum(1, keepdim=True)
    Tgt[torch.tensor(lab_img[trn], device=dev)] = F.one_hot(torch.tensor(lab_id[trn], device=dev), 1026).half()
    X_img = np.setdiff1d(np.arange(len(c["imgs"])), lab_img[hold]); X_id = np.zeros(len(X_img), int)
print("train imgs", len(X_img), "held out", nh, flush=True)

sys.path.insert(0, "src")
from classify_net import make_net, norm, augment, tta_views
net = make_net(1026, WIDTH, DROP).to(dev).to(memory_format=torch.channels_last)
import copy
syn = None
if SYNTH:
    # rendered silhouettes of the organizers' three pokeapi sources, labeled with anon ids via mapping.npz;
    # only dex numbers the mapping is sure of (trust.npz), so a wrong match cannot fight the real labels
    from sprites import load_masks, render_silhouettes
    if os.environ.get("RENDER") == "fit": from fable7_render import render_silhouettes  # renderer fitted to the real images (fable_notes.md round 7)
    if os.environ.get("RENDER") == "fit2": from fable9_render import render_silhouettes  # second fit: shading, edges, contrast (round 8)
    if os.environ.get("RENDER") == "lv": from fable10_render import render_silhouettes_lv as render_silhouettes  # difficulty levels (fable10_notes.md)
    mk, dex0 = load_masks(SYNTH)
    mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]
    ok = torch.tensor(np.isin(dex0.cpu().numpy() + 1, np.load("trust.npz")["dex"]), device=dev)
    syn = (mk[ok], torch.tensor(d2a, device=dev)[dex0[ok]])
    # HARD: optional per-mask weights over masks.npz rows, to render hard species more often
    synw = torch.tensor(np.load(os.environ["HARD"]), device=dev).float()[ok] if os.environ.get("HARD") else None
    print("synthetic sources", len(syn[0]), flush=True)
ema = copy.deepcopy(net).eval() if EMA else None
def ema_update():
    with torch.no_grad():
        for e, p in zip(ema.parameters(), net.parameters()): e.lerp_(p, 1 - EMA)
        # average batch-norm statistics too, so they match the averaged weights (copying them caused mid-run dips)
        for e, b in zip(ema.buffers(), net.buffers()): e.lerp_(b, 1 - EMA) if e.is_floating_point() else e.copy_(b)

steps = EPOCHS * (len(X_img) // BS)
# OPT=adamw: AdamW with weight decay WD (default 0.05) on weights only, for ARCH=cnx; LR is then the peak rate, e.g. 0.002
if os.environ.get("OPT") == "adamw":
    isw = lambda p: p.ndim > 1 and p.shape[0] != 1  # conv and linear weights; the (1, d, 1, 1) layer scales are not decayed
    dec = [p for p in net.parameters() if isw(p)]; nodec = [p for p in net.parameters() if not isw(p)]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=E("WD", 0.05)), dict(params=nodec, weight_decay=0.0)], lr=LR)
else: opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.15)
scaler = torch.amp.GradScaler()
Xi, Xy = torch.tensor(X_img, device=dev), torch.tensor(X_id, device=dev)

def predict(ix):
    model = ema if EMA else net
    model.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), 4096):
            x = norm(imgs[ix[k:k + 4096]].to(dev)[:, None]).to(memory_format=torch.channels_last)
            views = tta_views(x, "small" if ROT <= 60 else "full")
            out.append((sum(F.softmax(model(v).float(), 1) for v in views) / len(views)).cpu())
    net.train(); return torch.cat(out)

for ep in range(EPOCHS):
    p = torch.randperm(len(Xi), device=dev)
    for k in range(0, len(p) - BS + 1, BS):
        j = p[k:k + BS]
        x = augment(norm(imgs[Xi[j]].to(dev, non_blocking=True)[:, None]), ROT, SCALE, PHOTO, NOISE, FLIP).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            ys = Xy[j]
            if syn is not None:
                xs, k2 = render_silhouettes(syn[0], len(j), weights=synw)
                x = torch.cat([x, norm(xs * 255)]).to(memory_format=torch.channels_last); ys = torch.cat([ys, syn[1][k2]])
            out = net(x)
            loss = (-(Tgt[Xi[j]].float() * F.log_softmax(out.float(), 1)).sum(1).mean() if SOFT
                    else F.cross_entropy(out, ys, label_smoothing=LS))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if EMA: ema_update()
    if ep % 5 == 4 or ep == EPOCHS - 1:
        msg = f"ep {ep} loss {loss.item():.3f}"
        if nh:
            P = predict(lab_img[hold]); acc = (P.argmax(1).numpy() == lab_id[hold]).mean()
            msg += f" held-out acc {acc:.4f} mean maxprob {P.max(1).values.mean():.4f}"
        print(msg, flush=True)

if SWEEP: sys.exit(0)
TAG = TAG + (f"_{NAME}" if NAME else "")
P = predict(np.arange(len(imgs))).half().numpy()
np.savez(f"probs_s{SEED}_{TAG}.npz", P=P, hold_img=lab_img[hold], hold_id=lab_id[hold])
torch.save((ema if EMA else net).state_dict(), f"cls_s{SEED}_{TAG}.pt")
print("saved", flush=True)
