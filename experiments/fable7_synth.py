# render-only training A/B: which masks should the renders come from? arm "all3" = art + home + front sprites (masks.npz
# as is), arm "arthome" = art + home only, arm "sprites" = front sprites only. scored on real held-out images
# usage: fable7_synth.py ARM STEPS
import sys, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
import sprites, fable7_render, fable9_render
RENDER = {"new": fable7_render.render_silhouettes, "new9": fable9_render.render_silhouettes}.get(sys.argv[3] if len(sys.argv) > 3 else "", sprites.render_silhouettes)
from classify_net import make_net, norm
dev = "cuda"; arm, STEPS = sys.argv[1], int(sys.argv[2]); torch.manual_seed(0); BS = 128
torch.cuda.set_per_process_memory_fraction(0.10)
c = np.load("cache.npz"); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]; ids = np.zeros(len(c["imgs"]), int); ids[c["tr1"][lab]] = c["id1"][lab]; ids[c["tr2"][lab]] = c["id2"][lab]
mz = np.load("masks.npz"); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; ok = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"])
sel = ok & {"all3": mz["source"] >= 0, "arthome": mz["source"] < 2, "sprites": mz["source"] == 2, "art": mz["source"] == 0, "home": mz["source"] == 1}[arm]
mk = torch.tensor(mz["mask"][sel], device=dev).float()[:, None] / 255; yl = torch.tensor(d2a[mz["dex0"][sel]], device=dev); print(arm, "masks", len(mk), flush=True)
hx = torch.tensor(c["imgs"][hold], device=dev); ht = torch.tensor(ids[hold], device=dev); htrust = torch.tensor(np.isin(np.load("mapping.npz")["dex"][np.argsort(mp["anon"])][ids[hold] - 1], np.load("trust.npz")["dex"]), device=dev)
net = make_net(1026, 1.0).to(dev).to(memory_format=torch.channels_last); opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=STEPS, pct_start=0.15)
def evaluate():
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(hx), 256):
            x = norm(hx[k:k + 256][:, None]).to(memory_format=torch.channels_last); out.append((net(x).float().softmax(1) + net(x.flip(3)).float().softmax(1)).argmax(1))
    net.train(); okk = torch.cat(out) == ht; return okk.float().mean().item(), okk[htrust].float().mean().item()
t0 = time.time()
for s in range(STEPS):
    xs, j = RENDER(mk, BS); x = norm(xs * 255).to(memory_format=torch.channels_last)
    with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(x), yl[j])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if (s + 1) % (STEPS // 4) == 0: print(arm, "step", s + 1, "loss %.3f real held-out top-1 %.4f (trusted species %.4f)" % (loss.item(), *evaluate()), "%.0fs" % (time.time() - t0), flush=True)
