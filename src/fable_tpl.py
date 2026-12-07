# pilot: data-driven silhouette templates per id (align and average that id's training images),
# then re-rank the cnn's top-10 on held-out images by pose-searched normalized correlation
# usage: fable_tpl.py SCRATCHDIR [n_query]
import sys, time, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(8); S = sys.argv[1]; NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 4000; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 48  # images per id used to build a template
c = np.load("cache.npz"); lab = c["id1"] >= 0
img_id = -np.ones(len(c["imgs"]), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; ishold = np.zeros(len(img_id), bool); ishold[hold] = True
imgs = c["imgs"]
ANG = np.deg2rad(np.arange(0, 360, 10)); SCL = np.array([0.75, 0.9, 1.0, 1.1, 1.33])
TH = torch.tensor(np.array([[[np.cos(t) / s * f, -np.sin(t) / s, 0], [np.sin(t) / s * f, np.cos(t) / s, 0]] for f in (1, -1) for t in ANG for s in SCL]), dtype=torch.float32)
NP_ = len(TH); GRID = F.affine_grid(TH, (NP_, 1, 32, 32), align_corners=False)  # (P,32,32,2)

def dark(raw):  # uint8 (n,32,32) -> darkness, salt-and-pepper clipped, zero mean
    x = torch.tensor(raw).float() / 255; x = x.flatten(1)
    lo, hi = x.quantile(0.02, 1, keepdim=True), x.quantile(0.98, 1, keepdim=True)
    x = torch.minimum(torch.maximum(x, lo), hi); d = x.median(1, keepdim=True).values - x
    return d.view(-1, 1, 32, 32)
def warp_all(d):  # (n,1,32,32) -> (n,P,32,32) every pose
    n = len(d); return F.grid_sample(d.expand(n, NP_, 32, 32).reshape(1, n * NP_, 32, 32).transpose(0, 1).reshape(n * NP_, 1, 32, 32), GRID.repeat(n, 1, 1, 1), align_corners=False).view(n, NP_, 32, 32)
def zn(x):  # zero mean, unit norm over the last two dims
    x = x - x.mean((-1, -2), keepdim=True); return x / x.flatten(-2).norm(dim=-1).clamp(min=1e-6)[..., None, None]
def align(w, ref):  # w (n,P,32,32) standardized, ref (32,32) standardized -> ncc (n,), aligned (n,32,32)
    cc = torch.fft.irfft2(torch.fft.rfft2(w) * torch.fft.rfft2(ref).conj(), s=(32, 32))  # (n,P,32,32)
    v, ix = cc.flatten(1).max(1); p = ix // 1024; sy = (ix % 1024) // 32; sx = ix % 32
    best = w[torch.arange(len(w)), p]; r = torch.arange(32)
    al = best[torch.arange(len(w))[:, None, None], (r[None, :, None] + sy[:, None, None]) % 32, (r[None, None, :] + sx[:, None, None]) % 32]
    return v, al
def build(ids_imgs):
    d = dark(ids_imgs); sm = F.avg_pool2d(d, 3, 1, 1); snr = sm.flatten(1).std(1) / (d - sm).flatten(1).std(1)
    area = (sm.flatten(1) > 0.5 * sm.flatten(1).amax(1, keepdim=True)).float().mean(1); mid = (area >= area.quantile(0.3)) & (area <= area.quantile(0.7))
    ref = zn(sm[torch.where(mid, snr, -1.0).argmax(), 0]); w = zn(warp_all(sm))
    for it in range(3):
        v, al = align(w, ref); keep = v >= v.quantile(0.3); ref = zn((al[keep] * v[keep, None, None]).sum(0))
    return ref, v.mean().item()
t0 = time.time(); T = torch.zeros(1026, 32, 32); q = []
for j in range(1, 1026):
    idx = np.where((img_id == j) & ~ishold)[0][:NB]; T[j], m = build(imgs[idx]); q.append(m)
    if j % 100 == 0: print(j, "%.0fs" % (time.time() - t0), "mean ncc to template %.3f" % np.mean(q), flush=True)
np.save(S + "/templates.npy", T.numpy())
# queries
pos = np.full(len(img_id), -1); pos[hold] = np.arange(len(hold)); rs = np.random.RandomState(0); qi = np.sort(rs.choice(len(hold), NQ, replace=False))
P = ((H["m0"].astype(np.float32) + H["m1"] + H["m2"]) / 3)[qi]; true = img_id[hold[qi]]
pv, pc = torch.tensor(P[:, 1:]).topk(10, 1); pc = pc + 1; FT = torch.fft.rfft2(T).conj()
ncc = []
for k in range(0, NQ, 16):
    d = dark(imgs[hold[qi[k:k + 16]]]); w = zn(warp_all(d)); Fw = torch.fft.rfft2(w)  # (n,P,32,17)
    cc = torch.fft.irfft2(Fw[:, None] * FT[pc[k:k + 16]][:, :, None], s=(32, 32))  # (n,10,P,32,32)
    ncc.append(cc.flatten(2).amax(2))
    if k % 800 == 0: print("query", k, "%.0fs" % (time.time() - t0), flush=True)
ncc = torch.cat(ncc).numpy(); np.savez(S + "/tpl_scores.npz", ncc=ncc, pc=pc.numpy(), pv=pv.numpy(), true=true, qi=qi)
cnn_ok = pc[:, 0].numpy() == true; intop = (pc.numpy() == true[:, None]).any(1)
tpl_pick = pc.numpy()[np.arange(NQ), ncc.argmax(1)]
print("cnn top1 %.4f | truth in top10 %.4f | template-only top1 among top10 %.4f" % (cnn_ok.mean(), intop.mean(), (tpl_pick == true).mean()))
print("template-only on cnn-wrong images (truth in top10): %.4f  n=%d" % ((tpl_pick == true)[~cnn_ok & intop].mean(), (~cnn_ok & intop).sum()))
ll = -0.5 * np.log(1 - np.clip(ncc, 0, 0.999) ** 2); half = np.arange(NQ) % 2 == 0
for beta in (0, 10, 20, 40, 80, 160, 320):
    comb = np.log(pv.numpy() + 1e-6) + beta * ll; pick = pc.numpy()[np.arange(NQ), comb.argmax(1)]
    print("  beta %d: combined top1 %.4f (half A %.4f, half B %.4f)" % (beta, (pick == true).mean(), (pick == true)[half].mean(), (pick == true)[~half].mean()))
