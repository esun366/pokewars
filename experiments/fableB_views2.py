# second per-view cache: a dense neighbourhood of the identity view (small turns, zoom-out, blur, lower contrast, 1 px shifts, pairs of these)
# usage: fableB_views2.py SCRATCH weights.pt width tag    -> views2_<tag>.npy, hold2.npz (names)
import sys, numpy as np, torch
sys.path.insert(0, "src")
from classify_net import make_net, norm
import fableB_views as fv
dev = "cuda"
def view(x, f=0, r=0.0, z=1.0, dx=0.0, dy=0.0, b=0.0, c=1.0):
    if f: x = x.flip(3)
    if c != 1.0: x = fv.contrast(x, c)
    if b: x = fv.blur(x, b)
    if r or z != 1.0 or dx or dy: x = fv.aff(x, r, z, dx, dy)
    return x
BASE = [dict(), dict(r=5), dict(r=-5), dict(r=10), dict(r=-10), dict(z=0.95), dict(z=0.9), dict(z=0.85), dict(b=0.4), dict(b=0.6), dict(b=0.8), dict(c=0.9), dict(c=0.8), dict(c=0.7),
        dict(dx=1), dict(dx=-1), dict(dy=1), dict(dy=-1), dict(r=10, z=0.9), dict(r=-10, z=0.9), dict(r=15, z=0.9), dict(r=-15, z=0.9), dict(r=5, z=0.85), dict(r=-5, z=0.85),
        dict(b=0.6, z=0.9), dict(b=0.6, r=10), dict(b=0.6, r=-10), dict(c=0.8, z=0.9), dict(c=0.8, b=0.6), dict(c=0.8, r=10), dict(c=0.8, r=-10), dict(c=0.8, b=0.6, z=0.9)]
SPECS = [dict(s, f=f) for f in (0, 1) for s in BASE]
NAMES = ["f%d" % s["f"] + "".join(f"_{k}{v}" for k, v in s.items() if k != "f") for s in SPECS]
if __name__ == "__main__":
    S, W, WIDTH, TAG = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]); hi = np.load("probs_s191_split_locfit2.npz")["hold_img"]
    net = make_net(1026, WIDTH).to(dev); net.load_state_dict(torch.load(W, map_location=dev)); net.eval()
    out = np.zeros((len(SPECS), len(hi), 1026), np.float16)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(hi), 512):
            x = norm(imgs[hi[k:k + 512]].to(dev)[:, None])
            for v, s in enumerate(SPECS): out[v, k:k + 512] = net(view(x, **s)).float().cpu().numpy()
    np.save(f"{S}/views2_{TAG}.npy", out); np.savez(f"{S}/hold2.npz", names=np.array(NAMES)); print(TAG, "saved", out.shape, flush=True)
