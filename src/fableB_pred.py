# pooled probs of one classifier under a named view recipe, for a subset of images
# usage: fableB_pred.py weights.pt width RECIPE hold|needed|all OUT.npz     (saves P float16 and img, the image indices)
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "src")
from classify_net import make_net, norm
import fableB_views as fv
dev = "cuda"
W, WIDTH, RECIPE, SUB, OUT = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
fl = lambda base: [f"f{f}_{b}" for f in (0, 1) for b in base]
RECIPES = {"small": fl(["r0", "r15", "r-15", "r30", "r-30", "z0.9", "z1.1"]),
           "near16": fl(["r0", "r10", "r-10", "z0.9", "blur0.6", "c0.8", "r15_z0.9", "r-15_z0.9"]),
           "near24": fl(["r0", "r10", "r-10", "z0.9", "blur0.6", "c0.8", "r15_z0.9", "r-15_z0.9", "s2_0", "s-2_0", "s0_2", "s0_-2"]),
           "near32": fl(["r0", "r10", "r-10", "r15", "r-15", "r20", "r-20", "z0.9", "blur0.6", "c0.8", "c1.3", "r15_z0.9", "r-15_z0.9", "s2_0", "s-2_0", "s0_2"])}
if __name__ == "__main__":
    fns = [dict(fv.VIEWS)[nm] for nm in RECIPES[RECIPE]]
    c = np.load("cache.npz"); imgs = torch.tensor(c["imgs"]); lab = c["id1"] >= 0; hi = np.load("split.npz")["hold_img"]
    ix = hi if SUB == "hold" else np.arange(len(imgs)) if SUB == "all" else np.unique(np.concatenate([hi, c["te1"], c["te2"], c["tr1"][~lab], c["tr2"][~lab]]))
    net = make_net(1026, WIDTH).to(dev).to(memory_format=torch.channels_last); net.load_state_dict(torch.load(W, map_location=dev)); net.eval()
    P = np.zeros((len(ix), 1026), np.float16)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(ix), 512):
            x = norm(imgs[ix[k:k + 512]].to(dev)[:, None])
            P[k:k + 512] = (sum(F.softmax(net(fn(x).contiguous(memory_format=torch.channels_last)).float(), 1) for fn in fns) / len(fns)).cpu().numpy()
    np.savez(OUT, P=P, img=ix); print("saved", OUT, P.shape, "peak gpu MiB", torch.cuda.max_memory_allocated() >> 20, flush=True)
