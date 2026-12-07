# what still separates renders from real images? a small net is trained to tell them apart; its held-out accuracy
# (50% = indistinguishable) is reported for the fitted settings and for one-knob changes
# usage: fable8_disc.py '{cfg overrides}' ...
import sys, ast, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm
import fable9_render as fr
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.10)
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]); hold = np.load("split.npz")["hold_img"]; rs = np.random.RandomState(0)
tr = torch.tensor(np.setdiff1d(np.arange(len(imgs)), hold)); te = torch.tensor(rs.choice(hold, 3000, replace=False))
mz = np.load("masks2.npz"); mk = torch.tensor(mz["mask"], device=dev).float()[:, None] / 255
for spec in sys.argv[1:]:
    cfg = dict(fr.CFG, **ast.literal_eval(spec)); torch.manual_seed(0); net = make_net(2, 0.5).to(dev); opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=5e-4); STEPS = 1500
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, total_steps=STEPS, pct_start=0.15); net.train()
    for s in range(STEPS):
        xr = norm(imgs[tr[torch.randint(0, len(tr), (64,))]].to(dev)[:, None]); xs, _ = fr.render(mk, 64, cfg); xs = norm((xs * 255).round())
        x = torch.cat([xr, xs]); fl = torch.rand(128, device=dev) < 0.5; x = torch.where(fl[:, None, None, None], x.flip(3), x); y = torch.cat([torch.zeros(64), torch.ones(64)]).long().to(dev)
        with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        pr = torch.cat([net(norm(imgs[te[k:k + 500]].to(dev)[:, None])).float().softmax(1)[:, 1] for k in range(0, 3000, 500)]).cpu().numpy()
        ps = torch.cat([net(norm((fr.render(mk, 500, cfg)[0] * 255).round())).float().softmax(1)[:, 1] for _ in range(6)]).cpu().numpy()
    acc = ((pr < 0.5).mean() + (ps > 0.5).mean()) / 2; od = np.argsort(np.concatenate([pr, ps])); rank = np.empty(6000); rank[od] = np.arange(6000); auc = (rank[3000:].mean() - rank[:3000].mean()) / 3000 + 0.5
    print("%-60s real-vs-render accuracy %.3f, auc %.3f (real called real %.3f, renders called render %.3f)" % (spec, acc, auc, (pr < 0.5).mean(), (ps > 0.5).mean()), flush=True)
