# cpu pilot: short fine-tune of one saved classifier with noise-matched degradation of its training images,
# against the same fine-tune without it. usage: fable_ft.py MODE(deg|plain) STEPS
import sys, time, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
sys.path.insert(0, "src")
import classify_net; classify_net.dev = "cpu"
from classify_net import make_net, norm, augment
torch.set_num_threads(5); torch.manual_seed(0); mode, STEPS = sys.argv[1], int(sys.argv[2]); BS = 64
c = np.load("cache.npz"); lab = c["id1"] >= 0; hold = np.load("split.npz")["hold_img"]
img_id = np.zeros(len(c["imgs"]), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]; true = img_id[hold]
pz = np.load("pseudo_r3.npz"); pid = img_id.copy(); pid[pz["img"]] = pz["id"]; pid[hold] = 0; tr = np.where(pid > 0)[0]
net = make_net(1026, 1.0, 0.2); net.load_state_dict(torch.load("cls_s9_split_c45local.pt", map_location="cpu"))
def stats(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1)
    return np.quantile(f, .9, axis=1), np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1), np.abs(im - med).reshape(len(im), -1).mean(1)
im = c["imgs"][hold].astype(np.float32); bg, con, noi = stats(im); snr = con / (noi + 1); q = np.quantile(snr, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(q, snr, side="right") - 1, 0, 9)
rs = np.random.RandomState(0); sub = np.concatenate([rs.choice(np.where(dec == d)[0], 400, replace=False) for d in range(10)])
def evaluate():
    net.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(sub), 500):
            x = norm(torch.tensor(im[sub[k:k + 500]])[:, None]); out.append((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1))
    ok = torch.cat(out).numpy() == true[sub]; net.train(); return "all %.4f | by decile " % ok.mean() + " ".join("%.3f" % ok[d * 400:(d + 1) * 400].mean() for d in range(10))
print(mode, "before:", evaluate(), flush=True)
def degrade(x):  # x uint8-range float (n,32,32): lower contrast toward the background level and add gaussian noise
    n = len(x); f = x.flatten(1); b = f.quantile(0.9, 1)[:, None, None]; cn = (f.quantile(0.9, 1) - f.quantile(0.1, 1)).clamp(min=1)
    sg = (x - F.avg_pool2d(x[:, None], 3, 1, 1)[:, 0]).flatten(1).std(1) * 1.06  # rough per-image noise sigma
    alpha = torch.minimum(torch.ones(n), (70 + 60 * torch.rand(n)) / cn); tot = 22 + 18 * torch.rand(n)  # target sigma 22..40, the top half of the dataset range
    add = (tot ** 2 - (alpha * sg) ** 2).clamp(min=0).sqrt() * (torch.rand(n) < 0.7)
    alpha = torch.where(add > 0, alpha, torch.ones(n))
    return (b + alpha[:, None, None] * (x - b) + add[:, None, None] * torch.randn_like(x)).clamp(0, 255)
opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=5e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
imgs = c["imgs"]; t0 = time.time(); net.train()
for st in range(STEPS):
    j = tr[torch.randint(0, len(tr), (BS,)).numpy()]; x = torch.tensor(imgs[j]).float()
    if mode == "deg": x = degrade(x)
    x = augment(norm(x[:, None]), 45.0, 0.08, False, False, 0.5); loss = F.cross_entropy(net(x), torch.tensor(pid[j]))
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if st == 20: print("%.2fs per step" % ((time.time() - t0) / 21), flush=True)
    if (st + 1) % (STEPS // 3) == 0: print(mode, "step", st + 1, "loss %.3f" % loss.item(), evaluate(), "(%.0fs)" % (time.time() - t0), flush=True)
