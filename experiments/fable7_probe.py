# is each mask source a real source of the dataset? a model trained on real images only (cls_s0_split.pt, no renders,
# no pseudo labels) classifies renders made from each source separately; a true source should score near the
# model's real accuracy, a source the organizers did not use should score much lower. also other local folders
import sys, os, numpy as np, torch
from PIL import Image
sys.path.insert(0, "src")
import sprites; sprites.dev = "cpu"
from classify_net import make_net, norm
torch.set_num_threads(8); torch.manual_seed(0)
net = make_net(1026, 1.0); net.load_state_dict(torch.load("cls_s0_split.pt", map_location="cpu")); net.eval()
mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]; trust = np.load("trust.npz")["dex"]
def folder(d):
    out, lab = [], []
    for i in trust:
        for ext in ("png", "gif"):
            p = f"ext/{d}/{i}.{ext}"
            if os.path.exists(p) and os.path.getsize(p):
                a = Image.open(p).convert("RGBA").split()[3]; bb = a.getbbox()
                if bb is None: break
                a = a.crop(bb); w, h = a.size; m = max(w, h); sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2)); out.append(np.array(sq.resize((64, 64), Image.LANCZOS))); lab.append(i - 1); break
    return torch.tensor(np.stack(out)).float()[:, None] / 255, torch.tensor(d2a[np.array(lab)])
def acc(mk, y, n=4000):
    xs, j = sprites.render_silhouettes(mk, n); ok, top5 = [], []
    with torch.no_grad():
        for k in range(0, n, 500):
            x = norm(xs[k:k + 500] * 255); p = net(x).softmax(1) + net(x.flip(3)).softmax(1); ok.append(p.argmax(1) == y[j[k:k + 500]]); top5.append((p.topk(5, 1).indices == y[j[k:k + 500]][:, None]).any(1))
    return torch.cat(ok).float().mean().item(), torch.cat(top5).float().mean().item()
for d in ("art", "v_home", "sprites", "v_showdown", "v_back", "v_bw", "v_xy"):
    mk, y = folder(d); a, t5 = acc(mk, y); print("renders from %-16s (%4d species): real-trained model top-1 %.3f, top-5 %.3f" % (d, len(mk), a, t5), flush=True)
