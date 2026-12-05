# trains a dex classifier on synthetic noisy renders of real sprites, then maps anonymous ids to dex
# numbers by scoring each id's labeled images and solving an assignment problem
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "src")
torch.backends.cudnn.benchmark = True
dev = "cuda"; torch.manual_seed(0)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

def load(path):
    im = Image.open(path).convert("RGBA"); bb = im.getbbox(); im = im.crop(bb)
    w, h = im.size; s = max(w, h); sq = Image.new("RGBA", (s, s)); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.array(sq.resize((64, 64), Image.LANCZOS)).astype(np.float32) / 255
    gray = (a[..., :3] @ [0.299, 0.587, 0.114]); return np.stack([a[..., 3], gray]).astype(np.float32)
src = torch.tensor(np.stack([load(f"ext/{d}/{i}.png") for d in ("art", "sprites") for i in range(1, 1026)])).to(dev)
labels = torch.arange(2050, device=dev) % 1025
print("loaded", src.shape, flush=True)

def render(n):
    j = torch.randint(0, 2050, (n,), device=dev); x = src[j]
    ang = (torch.rand(n, device=dev) * 2 - 1) * np.pi / 3
    sc = 1 / (0.65 + 0.5 * torch.rand(n, device=dev))
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    th = torch.stack([torch.stack([cos * flip, -sin, (torch.rand(n, device=dev) - .5) * .4], 1),
                      torch.stack([sin * flip, cos, (torch.rand(n, device=dev) - .5) * .4], 1)], 1)
    g = F.affine_grid(th, (n, 2, 32, 32), align_corners=False)
    x = F.grid_sample(x, g, align_corners=False)
    alpha, gray = x[:, :1], x[:, 1:]
    bg = 0.65 + 0.3 * torch.rand(n, 1, 1, 1, device=dev)
    fg = 0.15 + 0.35 * torch.rand(n, 1, 1, 1, device=dev)
    tex = torch.rand(n, 1, 1, 1, device=dev) * 0.5
    obj = fg + tex * (gray - 0.5)
    img = bg * (1 - alpha) + obj * alpha
    img = img + (0.06 + 0.12 * torch.rand(n, 1, 1, 1, device=dev)) * torch.randn_like(img)
    sp = torch.rand_like(img); img = torch.where(sp < 0.01, 0.0, torch.where(sp > 0.995, 1.0, img))
    return img.clamp(0, 1), labels[j]

from classify_net import make_net
net = make_net(1025).to(dev).to(memory_format=torch.channels_last)
def norm(x): return (x - 0.65) / 0.22
opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=STEPS, pct_start=0.1)
for s in range(STEPS):
    x, y = render(256)
    with torch.autocast("cuda", torch.bfloat16):
        loss = F.cross_entropy(net(norm(x).to(memory_format=torch.channels_last)), y, label_smoothing=0.1)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if s % 2000 == 0: print("step", s, "loss", round(loss.item(), 3), flush=True)
torch.save(net.state_dict(), "synth.pt")

# score labeled real images per anonymous id
c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]]); m = ids >= 0
lab_img, lab_id = np.unique(np.stack([img_ids[m], ids[m]], 1), axis=0).T
net.eval(); S = torch.zeros(1026, 1025)
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for k in range(0, len(lab_img), 4096):
        x = norm(imgs[lab_img[k:k + 4096]].to(dev)[:, None].float() / 255)
        lp = (F.log_softmax(net(x).float(), 1) + F.log_softmax(net(x.flip(3)).float(), 1)).cpu() / 2
        S.index_add_(0, torch.tensor(lab_id[k:k + 4096]), lp)
cnt = np.bincount(lab_id, minlength=1026)[:, None]; S = (S.numpy() / np.maximum(cnt, 1))[1:]
top1 = S.argmax(1); print("ids whose top dex is unique:", len(np.unique(top1)), "of 1025", flush=True)
r, col = linear_sum_assignment(-S)
agree = (col == top1).mean(); print("assignment agrees with per-id argmax:", round(agree, 4), flush=True)
srt = np.sort(S, 1); print("median margin top1-top2 (mean logprob):", np.median(srt[:, -1] - srt[:, -2]).round(3), flush=True)
np.savez("mapping.npz", anon=np.arange(1, 1026), dex=col + 1, S=S)
