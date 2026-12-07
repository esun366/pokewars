# render pretraining against mixed training at the same total budget, scored on real held-out images
# usage: fable8_pre.py ARM STEPS BS WIDTH [MEMFRAC]
#   mixed : every batch is half real (labeled + pseudo_r6) and half fitted renders, for STEPS steps
#   preft : renders only for the first 2/3 of STEPS, then the mixed batches for the last 1/3
#   render: renders only for STEPS steps
import sys, copy, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm, augment, tta_views
import fable7_render as fr
dev = "cuda"; arm, STEPS, BS, WIDTH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); torch.manual_seed(0); np.random.seed(0)
if len(sys.argv) > 5: torch.cuda.set_per_process_memory_fraction(float(sys.argv[5]))
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]
ids = np.zeros(len(imgs), int); ps = np.load("pseudo_r6.npz"); ids[ps["img"]] = ps["id"]; ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
true = ids[hold].copy(); ids[hold] = 0; tr = torch.tensor(np.where(ids > 0)[0]); Y = torch.tensor(ids)
mz = np.load("masks2.npz"); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; ok = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"])
mk = torch.tensor(mz["mask"][ok], device=dev).float()[:, None] / 255; yl = torch.tensor(d2a[mz["dex0"][ok]], device=dev); print(arm, "real train images", len(tr), "masks", len(mk), flush=True)
hx = imgs[hold].float(); med = F.unfold(F.pad(hx[:, None], (1, 1, 1, 1), mode="replicate"), 3).median(1).values; q = med.quantile(torch.tensor([.1, .9]), 1); sn = ((q[1] - q[0]) / ((hx.flatten(1) - med).abs().mean(1) + 1)).numpy()
qd = np.quantile(sn, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(qd, sn, side="right") - 1, 0, 9)
net = make_net(1026, WIDTH).to(dev).to(memory_format=torch.channels_last); ema = copy.deepcopy(net).eval()
def evaluate(model):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(hold), 512):
            v = tta_views(norm(imgs[hold[k:k + 512]].to(dev)[:, None]).to(memory_format=torch.channels_last), "small"); out.append((sum(F.softmax(model(u).float(), 1) for u in v) / len(v)).argmax(1).cpu())
    o = torch.cat(out).numpy() == true; return "real held-out top-1 %.4f | by decile, noisiest first: " % o.mean() + " ".join("%.3f" % o[dec == d].mean() for d in range(10))
def batch(mixed):
    if not mixed:
        xs, j = fr.render_silhouettes(mk, BS); return norm(xs * 255), yl[j]
    i = tr[torch.randint(0, len(tr), (BS // 2,))]; x = augment(norm(imgs[i].to(dev)[:, None]), 45.0, 0.08, False, False); xs, j = fr.render_silhouettes(mk, BS // 2)
    return torch.cat([x, norm(xs * 255)]), torch.cat([Y[i].to(dev), yl[j]])
phases = {"mixed": [(STEPS, True, 1.0)], "render": [(STEPS, False, 1.0)], "preft": [(STEPS * 2 // 3, False, 1.0), (STEPS - STEPS * 2 // 3, True, 0.5)]}[arm]
LR = 0.2 * BS / 512; t0 = time.time(); done = 0
for n, mixed, lrs in phases:
    opt = torch.optim.SGD(net.parameters(), lr=LR * lrs, momentum=0.9, nesterov=True, weight_decay=5e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR * lrs, total_steps=n, pct_start=0.15); net.train()
    for s in range(n):
        x, y = batch(mixed)
        with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(x.to(memory_format=torch.channels_last)), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); done += 1
        with torch.no_grad():
            for e, p in zip(ema.parameters(), net.parameters()): e.lerp_(p, 0.001)
            for e, b in zip(ema.buffers(), net.buffers()): e.lerp_(b, 0.001) if e.is_floating_point() else e.copy_(b)
        if (s + 1) % max(n // 3, 1) == 0 or s + 1 == n: print(arm, "phase", "mixed" if mixed else "renders", "step", done, "loss %.3f" % loss.item(), evaluate(ema), "(%.0fs)" % (time.time() - t0), flush=True)
