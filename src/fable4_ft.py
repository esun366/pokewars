# gpu: fine-tune cls_s51_split_r4split.pt with clean images degraded to the contrast and noise of real noisy images
# (arm "deg") against the same fine-tune without the degradation (arm "plain"). usage: fable4_ft.py ARM [STEPS]
import sys, copy, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm, augment, tta_views
dev = "cuda"; arm = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000; torch.manual_seed(0); np.random.seed(0)
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]).to(dev); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]
ids = np.zeros(len(imgs), int); ps = np.load("pseudo_r4.npz"); ids[ps["img"]] = ps["id"]; ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
true = ids[hold].copy(); ids[hold] = 0; tr = torch.tensor(np.where(ids > 0)[0], device=dev); Y = torch.tensor(ids, device=dev)
def stats(ix):  # background level, contrast and noise measure per image, in gray levels
    out = []
    for k in range(0, len(ix), 8192):
        x = imgs[ix[k:k + 8192]].float(); med = F.unfold(F.pad(x[:, None], (1, 1, 1, 1), mode="replicate"), 3).median(1).values; q = med.quantile(torch.tensor([.1, .9], device=dev), 1)
        out.append(torch.stack([q[1], q[1] - q[0], (x.flatten(1) - med).abs().mean(1)], 1))
    return torch.cat(out)
st = stats(tr); snr = st[:, 1] / (st[:, 2] + 1); lo, hi = snr.quantile(0.3), snr.quantile(0.7)
clean, noisy = torch.where(snr >= hi)[0], torch.where(snr <= lo)[0]; print(arm, "train images", len(tr), "clean pool", len(clean), "noisy targets", len(noisy), flush=True)
sh = stats(torch.tensor(hold, device=dev)); sn = (sh[:, 1] / (sh[:, 2] + 1)).cpu().numpy(); qd = np.quantile(sn, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(qd, sn, side="right") - 1, 0, 9)
net = make_net(1026, 1.5).to(dev).to(memory_format=torch.channels_last); net.load_state_dict(torch.load("cls_s51_split_r4split.pt", map_location=dev)); ema = copy.deepcopy(net).eval()
def predict(model, ix):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), 2048):
            x = norm(imgs[ix[k:k + 2048]][:, None]).to(memory_format=torch.channels_last); v = tta_views(x, "small"); out.append((sum(F.softmax(model(u).float(), 1) for u in v) / len(v)).cpu())
    return torch.cat(out)
hix = torch.tensor(hold, device=dev); P0 = predict(ema, hix); ok0 = P0.argmax(1).numpy() == true
rep = lambda ok: "top-1 %.4f | by decile, noisiest first: " % ok.mean() + " ".join("%.3f" % ok[dec == d].mean() for d in range(10))
print("start model:", rep(ok0), flush=True)
G = 255 * 0.22  # gray levels per unit of normalized input
def degrade(x, src, tgt):  # x normalized (n,1,32,32); src, tgt: rows of st for the clean images and for random real noisy images
    b = ((src[:, 0] / 255 - 0.65) / 0.22)[:, None, None, None]; a = torch.minimum(torch.ones_like(src[:, 1]), tgt[:, 1] / src[:, 1].clamp(min=1))
    add = (tgt[:, 2] ** 2 - (a * src[:, 2]) ** 2).clamp(min=0).sqrt() / 0.733 / G  # 0.733: noise measure per unit of gaussian sigma (fable_degrade.py)
    x = b + a[:, None, None, None] * (x - b) + ((tgt[:, 0] - src[:, 0]) / G)[:, None, None, None] + add[:, None, None, None] * torch.randn_like(x)
    return x.clamp((0 - 0.65) / 0.22, (1 - 0.65) / 0.22)
opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=5e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0003)
net.train(); t0 = time.time()
for s in range(STEPS):
    j = torch.randint(0, len(tr), (384,), device=dev); jc = clean[torch.randint(0, len(clean), (128,), device=dev)]; jn = noisy[torch.randint(0, len(noisy), (128,), device=dev)]
    x = augment(norm(imgs[tr[torch.cat([j, jc])]][:, None]), 30.0, 0.08, False, False)
    if arm == "deg": x = torch.cat([x[:384], degrade(x[384:], st[jc], st[jn])])
    with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(x.to(memory_format=torch.channels_last)), Y[tr[torch.cat([j, jc])]])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        for e, p in zip(ema.parameters(), net.parameters()): e.lerp_(p, 0.001)
        for e, b in zip(ema.buffers(), net.buffers()): e.lerp_(b, 0.001) if e.is_floating_point() else e.copy_(b)
    if (s + 1) % 1000 == 0:
        ok = predict(ema, hix).argmax(1).numpy() == true; print(arm, "step", s + 1, "loss %.3f" % loss.item(), rep(ok), "(%.0fs)" % (time.time() - t0), flush=True); net.train()
P1 = predict(ema, hix); ok = P1.argmax(1).numpy() == true; nz = dec <= 2
print(arm, "final:", rep(ok)); print(arm, "vs start: %+.4f overall, %+.4f on the three noisiest deciles | fixed %d, broke %d" % (ok.mean() - ok0.mean(), ok[nz].mean() - ok0[nz].mean(), (ok & ~ok0).sum(), (~ok & ok0).sum()))
Pm = (P0 + P1) / 2; print(arm, "mean of start and fine-tuned probs: top-1 %.4f" % (Pm.argmax(1).numpy() == true).mean(), flush=True)
if ok.mean() - ok0.mean() >= 0.003:
    P = predict(ema, torch.arange(len(imgs), device=dev)).half().numpy(); np.savez(f"probs_ft_{arm}.npz", P=P, hold_img=hold, hold_id=true); torch.save(ema.state_dict(), f"cls_ft_{arm}.pt"); print("saved", flush=True)
