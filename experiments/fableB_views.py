# per-view logits of one classifier on the held-out images, for offline tta search
# usage: fableB_views.py SCRATCH weights.pt width tag
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm
dev = "cuda"

def aff(x, deg=0.0, scale=1.0, dx=0.0, dy=0.0):
    # same convention as classify_net._affine; dx, dy in pixels
    a = np.deg2rad(deg); s = 1 / scale
    th = torch.tensor([[np.cos(a) * s, -np.sin(a) * s, dx / 16], [np.sin(a) * s, np.cos(a) * s, dy / 16]], device=x.device, dtype=x.dtype)
    g = F.affine_grid(th[None].expand(len(x), 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x - 1.5, g, align_corners=False) + 1.5

def blur(x, sig):
    k = torch.arange(-2, 3, device=x.device, dtype=x.dtype); k = torch.exp(-k ** 2 / (2 * sig ** 2)); k /= k.sum()
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 5)); return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1))

def median3(x):
    p = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3); return p.median(1).values.view_as(x)

def contrast(x, g):  # stretch around the per-image median
    m = x.flatten(1).median(1).values.view(-1, 1, 1, 1); return (x - m) * g + m

VIEWS = []  # (name, fn)
for f in (0, 1):
    fl = (lambda x: x) if f == 0 else (lambda x: x.flip(3))
    for r in (0, 10, -10, 15, -15, 20, -20, 30, -30, 45, -45, 60, -60, 90, -90, 180):
        VIEWS.append((f"f{f}_r{r}", lambda x, fl=fl, r=r: aff(fl(x), r) if r else fl(x)))
    for z in (0.8, 0.9, 1.1, 1.2): VIEWS.append((f"f{f}_z{z}", lambda x, fl=fl, z=z: aff(fl(x), 0, z)))
    for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)): VIEWS.append((f"f{f}_s{dx}_{dy}", lambda x, fl=fl, dx=dx, dy=dy: aff(fl(x), 0, 1, dx, dy)))
    VIEWS.append((f"f{f}_blur0.6", lambda x, fl=fl: blur(fl(x), 0.6)))
    VIEWS.append((f"f{f}_med3", lambda x, fl=fl: median3(fl(x))))
    VIEWS.append((f"f{f}_c1.3", lambda x, fl=fl: contrast(fl(x), 1.3)))
    VIEWS.append((f"f{f}_c0.8", lambda x, fl=fl: contrast(fl(x), 0.8)))
    for r in (15, -15):
        for z in (0.9, 1.1): VIEWS.append((f"f{f}_r{r}_z{z}", lambda x, fl=fl, r=r, z=z: aff(fl(x), r, z)))
NAMES = [n for n, _ in VIEWS]

if __name__ == "__main__":
    S, W, WIDTH, TAG = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"])
    z = np.load("probs_s191_split_locfit2.npz"); hi, hid = z["hold_img"], z["hold_id"]
    net = make_net(1026, WIDTH).to(dev); net.load_state_dict(torch.load(W, map_location=dev)); net.eval()
    out = np.zeros((len(VIEWS), len(hi), 1026), np.float16)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(hi), 512):
            x = norm(imgs[hi[k:k + 512]].to(dev)[:, None])
            for v, (_, fn) in enumerate(VIEWS): out[v, k:k + 512] = net(fn(x)).float().cpu().numpy()
    np.save(f"{S}/views_{TAG}.npy", out); np.savez(f"{S}/hold.npz", hi=hi, hid=hid, names=np.array(NAMES))
    p = torch.tensor(out[[0, NAMES.index("f1_r0")]].astype(np.float32)).softmax(2)
    print(TAG, "views", len(VIEWS), "peak gpu MiB", torch.cuda.max_memory_allocated() >> 20)
    print("1 view %.4f  2 views %.4f" % ((p[0].argmax(1).numpy() == hid).mean(), ((p[0] + p[1]).argmax(1).numpy() == hid).mean()))
