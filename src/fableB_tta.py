# offline tta search on cached per-view logits (fableB_views.py): per-view accuracy, named view sets, pooling rules, oracle, greedy selection
# usage: fableB_tta.py SCRATCH tag
import sys, numpy as np, torch
from scipy import ndimage
torch.set_num_threads(8)
S, TAG = sys.argv[1], sys.argv[2]
h = np.load(S + "/hold.npz"); hi, hid, names = h["hi"], h["hid"], list(h["names"]); n = len(hi)
L = np.load(f"{S}/views_{TAG}.npy", mmap_mode="r"); V = len(names); yt = torch.tensor(hid).long()
def snr(im):
    med = np.stack([ndimage.median_filter(x, 3) for x in im]); f = med.reshape(len(im), -1); return (np.quantile(f, .9, axis=1) - np.quantile(f, .1, axis=1)) / (np.abs(im - med).reshape(len(im), -1).mean(1) + 1)
s = snr(np.load("cache.npz")["imgs"][hi].astype(np.float32)); q = np.quantile(s, np.linspace(0, 1, 11)); q[0], q[-1] = -1, 1e9; dec = np.searchsorted(q, s, side="right") - 1
np.save(S + "/dec.npy", dec)
# log-probs per view, float16 in ram (2 GB for 64 views)
LP = torch.empty(V, n, 1026, dtype=torch.float16)
for v in range(V): LP[v] = torch.tensor(np.asarray(L[v]).astype(np.float32)).log_softmax(1).half()
ok1 = torch.stack([LP[v].float().argmax(1) == yt for v in range(V)]).numpy()
mx = torch.stack([LP[v].float().max(1).values for v in range(V)])  # log max prob per view
print("== single views (top-1 %)"); print("  ".join(f"{nm} {100 * ok1[v].mean():.2f}" for v, nm in enumerate(names)))
print("oracle, any view right: %.4f; any of the flip0/flip1 rotations within 30: %.4f" % (ok1.any(0).mean(), ok1[[names.index(f"f{f}_r{r}") for f in (0, 1) for r in (0, 15, -15, 30, -30)]].any(0).mean()))
half = np.random.RandomState(0).rand(n) < 0.5
def pool(ix, w=None, kind="prob", temp=1.0):
    w = np.ones(len(ix)) if w is None else np.asarray(w, float); acc = torch.zeros(n, 1026)
    for v, wv in zip(ix, w):
        x = LP[v].float()
        if temp != 1.0: x = (x / temp).log_softmax(1)
        acc += wv * (x.exp() if kind == "prob" else x)
    acc /= w.sum(); return acc.log_softmax(1) if kind != "prob" else acc.clamp(min=1e-9).log()
def rep(tag, lp, deciles=False):
    ok = (lp.argmax(1) == yt).numpy(); nll = -lp[torch.arange(n), yt].numpy()
    print(f"{tag}: top-1 {100 * ok.mean():.2f} (halves {100 * ok[half].mean():.2f} / {100 * ok[~half].mean():.2f}) nll {nll.mean():.4f}" + ("  deciles " + " ".join("%.1f" % (100 * ok[dec == k].mean()) for k in range(10)) if deciles else ""), flush=True); return ok
I = lambda *nm: [names.index(x) for x in nm]
fr = lambda rots, fl=(0, 1): [names.index(f"f{f}_r{r}") for f in fl for r in rots]
zo = lambda zs: [names.index(f"f{f}_z{z}") for f in (0, 1) for z in zs]
sh = [v for v, nm in enumerate(names) if "_s" in nm]; ph = [v for v, nm in enumerate(names) if any(t in nm for t in ("blur", "med", "_c"))]; rz = [v for v, nm in enumerate(names) if "_r" in nm and "_z" in nm]
SETS = {"1 view": I("f0_r0"), "flip (2)": fr([0]), "small (14)": fr([0, -15, 15, -30, 30]) + zo([0.9, 1.1]),
        "rot<=15 (6)": fr([0, 15, -15]), "rot<=20 +10 (10)": fr([0, 10, -10, 20, -20]), "rot<=30 (10)": fr([0, 15, -15, 30, -30]), "rot<=30 dense (18)": fr([0, 10, -10, 15, -15, 20, -20, 30, -30]),
        "rot<=45 (14)": fr([0, 15, -15, 30, -30, 45, -45]), "rot<=60 (18)": fr([0, 15, -15, 30, -30, 45, -45, 60, -60]), "rot<=90 (22)": fr([0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90]),
        "right angles (8)": fr([0, 90, -90, 180]), "small + 45,60,90 (26)": fr([0, -15, 15, -30, 30, 45, -45, 60, -60, 90, -90]) + zo([0.9, 1.1]),
        "small + zoom 0.8,1.2 (18)": fr([0, -15, 15, -30, 30]) + zo([0.8, 0.9, 1.1, 1.2]), "small + shifts (22)": fr([0, -15, 15, -30, 30]) + zo([0.9, 1.1]) + sh,
        "small + photometric (22)": fr([0, -15, 15, -30, 30]) + zo([0.9, 1.1]) + ph, "small + rot-zoom (22)": fr([0, -15, 15, -30, 30]) + zo([0.9, 1.1]) + rz,
        "small + shifts + rot-zoom + dense (38)": sorted(set(fr([0, 10, -10, 15, -15, 20, -20, 30, -30]) + zo([0.9, 1.1]) + sh + rz)), "all (%d)" % V: list(range(V))}
print("== view sets, mean of probs"); base = None
for k, ix in SETS.items():
    o = rep(k, pool(ix), deciles=k in ("flip (2)", "small (14)", "rot<=90 (22)", "small + shifts + rot-zoom + dense (38)"))
    if k == "small (14)": base = o
    elif base is not None: print("    vs small: fixed %d broke %d" % ((o & ~base).sum(), (~o & base).sum()))
print("== pooling rules on small (14) and on all")
for k in ("small (14)", "all (%d)" % V):
    ix = SETS[k]; rep(k + " mean log-prob", pool(ix, kind="log")); rep(k + " mean log-prob temp 1.5 per view", pool(ix, kind="log", temp=1.5))
    for g in (1.0, 3.0): rep(k + f" probs weighted by max prob ** {g}", torch.stack([LP[v].float().exp() * (mx[v] * g).exp()[:, None] for v in ix]).sum(0).clamp(min=1e-9).log().log_softmax(1))
    m = mx[ix].argmax(0); rep(k + " most confident view only", torch.stack([LP[v].float() for v in ix])[m, torch.arange(n)])
print("== greedy forward selection with repeats (min nll on half A), scored on half B")
for kind in ("prob", "log"):
    f = (lambda x: x.exp()) if kind == "prob" else (lambda x: x)
    for sel, tst, nm in ((half, ~half, "A->B"), (~half, half, "B->A")):
        si = torch.tensor(np.where(sel)[0]); ys = yt[si]; acc = torch.zeros(len(si), 1026); chosen = []; best = 1e9
        for step in range(24):
            sc = []
            for v in range(V):
                t = (acc + f(LP[v][si].float())) / (step + 1); lp = t.clamp(min=1e-9).log() if kind == "prob" else t.log_softmax(1); sc.append(-lp[torch.arange(len(si)), ys].mean().item())
            v = int(np.argmin(sc))
            if sc[v] > best - 1e-5: break
            best = sc[v]; chosen.append(v); acc += f(LP[v][si].float())
        w = np.bincount(chosen, minlength=V); ix = np.where(w)[0]; lp = pool(ix, w[ix], kind); ok = (lp.argmax(1) == yt).numpy(); b = (pool(SETS["small (14)"], kind=kind).argmax(1) == yt).numpy()
        print(f"{kind} {nm}: chose {[(names[i], int(w[i])) for i in ix]}\n    selection half top-1 {100 * ok[sel].mean():.2f} (small {100 * b[sel].mean():.2f}); test half top-1 {100 * ok[tst].mean():.2f} (small {100 * b[tst].mean():.2f})", flush=True)
