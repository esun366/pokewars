# a stronger real-vs-render discriminator, and a look at what it keys on: montage of the held-out real images it is surest are real
# (things the renderer never makes) and the renders it is surest are renders (things real images never show)
# usage: fable10_disc.py OUT_PREFIX STEPS WIDTH ['{cfg overrides}' [lv]]
import sys, ast, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, "src")
from classify_net import make_net, norm
import fable10_render as fr
dev = "cuda"; OUT, STEPS, W = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); cfg = dict(fr.CFG, **(ast.literal_eval(sys.argv[4]) if len(sys.argv) > 4 else {}))
LVM = len(sys.argv) > 5 and sys.argv[5] == "lv"  # fifth argument "lv": compare with the level renderer instead
if not LVM: cfg["aspect"] = cfg["aspect"] if len(sys.argv) > 4 else 0.0
render = (lambda m, n, c, w: fr.render_lv(m, n, w)) if LVM else fr.render
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]); hold = np.load("split.npz")["hold_img"]; rs = np.random.RandomState(0)
tr = torch.tensor(np.setdiff1d(np.arange(len(imgs)), hold)); te = torch.tensor(rs.choice(hold, 6000, replace=False))
mz = np.load("fable10_masks.npz"); mk = torch.tensor(mz["mask"], device=dev).float()[:, None] / 255; w = torch.tensor(np.load("fable10_maskw.npy"), device=dev)
torch.manual_seed(0); net = make_net(2, W).to(dev); opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, total_steps=STEPS, pct_start=0.15); net.train()
for s in range(STEPS):
    xr = norm(imgs[tr[torch.randint(0, len(tr), (64,))]].to(dev)[:, None]); xs, _ = render(mk, 64, cfg, w); xs = norm((xs * 255).round())
    x = torch.cat([xr, xs]); fl = torch.rand(128, device=dev) < 0.5; x = torch.where(fl[:, None, None, None], x.flip(3), x); y = torch.cat([torch.zeros(64), torch.ones(64)]).long().to(dev)
    with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(x), y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if s % 2000 == 1999: print("step", s + 1, "loss %.3f" % loss.item(), flush=True)
net.eval()
with torch.no_grad():
    pr = torch.cat([net(norm(imgs[te[k:k + 500]].to(dev)[:, None])).float().softmax(1)[:, 1] for k in range(0, 6000, 500)]).cpu().numpy()
    R = [render(mk, 500, cfg, w)[0] for _ in range(12)]; xr = (torch.cat(R) * 255).round(); ps = torch.cat([net(norm(xr[k:k + 500])).float().softmax(1)[:, 1] for k in range(0, 6000, 500)]).cpu().numpy()
od = np.argsort(np.concatenate([pr, ps])); rank = np.empty(12000); rank[od] = np.arange(12000); auc = (rank[6000:].mean() - rank[:6000].mean()) / 6000 + 0.5
print("accuracy %.3f auc %.3f (real called real %.3f, renders called render %.3f); real with p(render) < 0.05: %.3f; renders with p(render) > 0.95: %.3f" % (((pr < 0.5).mean() + (ps > 0.5).mean()) / 2, auc, (pr < 0.5).mean(), (ps > 0.5).mean(), (pr < 0.05).mean(), (ps > 0.95).mean()))
ri = imgs[te].numpy(); xi = xr[:, 0].cpu().numpy().astype(np.uint8)
def grid(a, idx): return np.concatenate([np.concatenate([np.pad(a[i], 1, constant_values=128) for i in idx[r * 24:(r + 1) * 24]], 1) for r in range(len(idx) // 24)], 0)
rows = [grid(ri, np.argsort(pr)[:96]), np.zeros((6, 34 * 24), np.uint8), grid(xi, np.argsort(-ps)[:96]), np.zeros((6, 34 * 24), np.uint8), grid(ri, np.argsort(-pr)[:48]), np.zeros((6, 34 * 24), np.uint8), grid(xi, np.argsort(ps)[:48])]
im = np.concatenate(rows, 0); Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.NEAREST).save(OUT + ".png"); np.savez(OUT + ".npz", pr=pr, ps=ps, te=te.numpy())
