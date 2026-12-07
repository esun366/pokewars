# per-species-group accuracy of a real-trained classifier on renders of the named variants (sources 5, 6)
import sys, re, numpy as np, torch
sys.path.insert(0, "src")
import fable9_render as fr
from classify_net import make_net, norm
torch.set_num_threads(10); torch.manual_seed(0); dev = "cpu"
net = make_net(1026, 1.5); net.load_state_dict(torch.load("cls_s191_split_locfit2.pt", map_location=dev)); net.eval()
mz = dict(np.load("fable10_masks.npz")); mp = np.load("mapping.npz"); d2a = np.zeros(1025, int); d2a[mp["dex"] - 1] = mp["anon"]
sel = np.where(np.isin(mz["dex0"] + 1, np.load("trust.npz")["dex"]) & (mz["source"] >= 5))[0]; mk = torch.tensor(mz["mask"][sel]).float()[:, None] / 255; y = d2a[mz["dex0"][sel]]
cfg = dict(fr.CFG, occ_p=0.0, noise=(0.03, 0.06)); ok, jj = [], []  # clean renders: this asks only whether the shape is known
with torch.no_grad():
    for k in range(8):
        xs, j = fr.render(mk, 500, cfg); x = norm(xs * 255); ok.append(((net(x).softmax(1) + net(x.flip(3)).softmax(1)).argmax(1).numpy() == y[j.numpy()])); jj.append(j.numpy())
ok, jj = np.concatenate(ok), np.concatenate(jj); grp = np.array([re.match(r"\d+", n).group() for n in mz["name"][sel]])
print("clean renders of named variants: top-1 %.3f" % ok.mean())
for g in sorted(set(grp), key=int): m = grp[jj] == g; print("  %s: masks %d acc %.2f" % (g, (grp == g).sum(), ok[m].mean()), end=";")
per = {}
for o, j in zip(ok, jj): per.setdefault(str(mz["name"][sel][j]) + "/s%d" % mz["source"][sel][j], []).append(o)
print("\nworst:", sorted((round(float(np.mean(v)), 2), k) for k, v in per.items() if len(v) >= 4)[:60])
