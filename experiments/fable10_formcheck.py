# is a mask set a real source? a real-trained classifier scores renders of real sources ~90%+ and of non-sources ~50% (fable_notes round 7)
# usage: fable10_formcheck.py MASKS.npz [N]
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
import fable9_render as fr
from classify_net import make_net, norm
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(10); torch.manual_seed(0); N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
net = make_net(1026, 1.5).to(dev); net.load_state_dict(torch.load("cls_s191_split_locfit2.pt", map_location=dev)); net.eval()
mz = np.load(sys.argv[1]); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]
tr = np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"]); pk = pd.read_csv("ext/pokemon.csv"); nm = dict(zip(pk.id, pk.identifier))
def acc(sel, n=N):
    mk = torch.tensor(mz["mask"][sel], device=dev).float()[:, None] / 255; y = d2a[mz["dex0"][sel]]; ok, jj = [], []
    with torch.no_grad():
        for k in range(0, n, 500):
            xs, j = fr.render(mk, 500); x = norm(xs * 255); p = (net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1).cpu().numpy(); ok.append(p == y[j.cpu().numpy()]); jj.append(j.cpu().numpy())
    return np.concatenate(ok), np.concatenate(jj)
for s in np.unique(mz["source"]):
    sel = np.where(tr & (mz["source"] == s))[0]; ok, j = acc(sel); print("source %d: masks %d, render top-1 %.4f" % (s, len(sel), ok.mean()), flush=True)
    if s >= 3:
        kind = lambda t: next((k for k in ("mega", "gmax", "alola", "galar", "hisui", "paldea", "totem") if "-" + k in t), "other")
        kd = np.array([kind(nm.get(int(str(i).split("-")[0]), "x") + "-" + str(i)) for i in mz["name"][sel]])
        for k in np.unique(kd): print("    %-6s masks %3d top-1 %.3f" % (k, (kd == k).sum(), ok[kd[j] == k].mean()))
        if s == 3:
            per = {}
            for o, jj in zip(ok, j): per.setdefault(str(mz["name"][sel][jj]), []).append(o)
            bad = sorted((np.mean(v), k, len(v)) for k, v in per.items() if len(v) >= 5)
            print("    worst forms:", [(k, round(a, 2)) for a, k, n in bad[:50]]); print("    count of forms under 0.5: %d of %d" % (sum(a < 0.5 for a, k, n in bad), len(bad)))
