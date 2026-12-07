# scores anon templates (map2_templates_*.npz) against real dex silhouettes with a rotation/flip search,
# assigns by hungarian, validates by split halves; writes mapping2.npz and map2_check.png
import os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from map2_templates import C, R0, normalise, grid_for

torch.set_num_threads(4)
K = "/home/eric/dev/kaggle/"
ROT = np.arange(0, 360, 5)
POSES = [(a, f) for f in (False, True) for a in ROT]


def dex_masks(kind):
    out = np.zeros((1025, C, C), np.float32)
    for d in range(1, 1026):
        im = Image.open(f"{K}ext/{kind}/{d}.png").convert("RGBA")
        a = im.getchannel("A")
        a = a.resize((96, 96), Image.BOX) if a.size[0] > 96 else a
        x = np.asarray(a, np.float32) / 255
        ys, xs = np.mgrid[:96, :96]
        m0 = x.sum()
        cx, cy = (x * xs).sum() / m0, (x * ys).sum() / m0
        r = np.sqrt((x * ((xs - cx) ** 2 + (ys - cy) ** 2)).sum() / m0)
        # downsample by area so the radius is near R0, then resample onto the canvas
        n = max(int(round(96 * R0 / r)), 8)
        x = np.asarray(a.resize((n, n), Image.BOX), np.float32) / 255
        out[d - 1] = normalise(torch.from_numpy(x)[None])[0].numpy()
    return out


def blur(x, sigma=1.0):
    k = torch.arange(-3, 4, dtype=torch.float32)
    k = torch.exp(-k ** 2 / 2 / sigma ** 2); k /= k.sum()
    x = x[:, None]
    x = F.conv2d(F.pad(x, (3, 3, 0, 0)), k.view(1, 1, 1, 7))
    x = F.conv2d(F.pad(x, (0, 0, 3, 3)), k.view(1, 1, 7, 1))
    return x[:, 0]


def feat(x):
    # blur, shrink to 32x32, centre and unit-normalise
    x = F.interpolate(blur(torch.as_tensor(x))[:, None], size=(32, 32), mode="area")[:, 0].flatten(1)
    x = x - x.mean(1, keepdim=True)
    return x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)


def dex_views(masks):
    # (1025,P,1024) features of every rotated/flipped dex silhouette
    P = len(POSES)
    c = torch.full((P,), (C - 1) / 2)
    g = grid_for(c, c, torch.ones(P), [a for a, _ in POSES], [f for _, f in POSES], C)
    out = torch.zeros(len(masks), P, 1024)
    for i in range(0, len(masks), 64):
        m = torch.as_tensor(masks[i:i + 64])
        n = len(m)
        v = F.grid_sample(m[:, None].expand(n, P, C, C).reshape(n * P, 1, C, C),
                          g[None].expand(n, P, C, C, 2).reshape(n * P, C, C, 2), align_corners=False)
        out[i:i + n] = feat(v[:, 0]).view(n, P, 1024)
    return out


def score(tpl, views):
    # S[a,d] = max over poses of pearson(template a, dex d pose); also argmax pose
    t = feat(tpl)
    S = torch.zeros(len(t), len(views)); P = torch.zeros(len(t), len(views), dtype=torch.long)
    for i in range(0, len(views), 64):
        v = views[i:i + 64]
        s = torch.einsum("af,dpf->adp", t, v)
        S[:, i:i + len(v)], P[:, i:i + len(v)] = s.max(2)
    return S.numpy(), P.numpy()


FINE = [(da, sc) for da in (-4, -2, 0, 2, 4) for sc in (0.9, 0.95, 1.0, 1.05, 1.1)]
SH = 1


def rerank(tpl, masks, S, P, topk=20):
    # refine the top candidates per anon with finer rotation, scale and +-SH px shift; refined >= coarse
    S = S.copy()
    t = feat(tpl).view(-1, 32, 32)
    tf = torch.fft.rfft2(t)
    c = (C - 1) / 2
    V = len(FINE)
    idx = torch.tensor(list(range(SH + 1)) + list(range(32 - SH, 32)))
    for a in range(len(tpl)):
        cand = np.argsort(-S[a])[:topk]
        ang = [POSES[P[a, d]][0] + da for d in cand for da, _ in FINE]
        flp = [POSES[P[a, d]][1] for d in cand for _ in FINE]
        scl = torch.tensor([sc for _ in cand for _, sc in FINE])
        n = len(ang)
        g = grid_for(torch.full((n,), c), torch.full((n,), c), scl, ang, flp, C)
        src = torch.as_tensor(masks[cand])[:, None, None].expand(topk, V, 1, C, C).reshape(n, 1, C, C)
        v = feat(F.grid_sample(src, g, align_corners=False)[:, 0]).view(n, 32, 32)
        cc = torch.fft.irfft2(torch.fft.rfft2(v).conj() * tf[a], s=(32, 32))[:, idx][:, :, idx]
        best = cc.reshape(topk, -1).max(1).values.numpy()
        S[a, cand] = np.maximum(S[a, cand], best)
    return S


def assign(S):
    r, c = linear_sum_assignment(-S)
    dex = np.zeros(len(S), int); dex[r] = c + 1
    return dex


def margin(S):
    top = np.sort(S, 1)
    return top[:, -1] - top[:, -2]


def main():
    tp = {k: np.zeros((1025, C, C), np.float32) for k in ("full", "half_a", "half_b")}
    fit = np.zeros((1025, 3), np.float32)
    for s in range(3):
        z = np.load(f"{K}map2_templates_{s}.npz")
        ids = np.arange(s, 1025, 3)
        for k in tp:
            tp[k][ids] = z[k][ids]
        fit[ids] = z["fit"][ids]
    print("template fit (mean corr of images to template) median", np.median(fit[:, 0]), "min", fit[:, 0].min())
    masks = {k: dex_masks(k) for k in ("art", "sprites")}
    res = {}
    for k in masks:
        v = dex_views(masks[k])
        for t in tp:
            S0, P0 = score(tp[t], v)
            res[t, k] = (rerank(tp[t], masks[k], S0, P0), P0, S0)
        del v
    for t in tp:
        res[t, "max"] = (np.maximum(res[t, "art"][0], res[t, "sprites"][0]),)
    for k in ("art", "sprites", "max"):
        m = {t: assign(res[t, k][0]) for t in tp}
        S = res["full", k][0]
        print(f"{k:8s} full: margin median {np.median(margin(S)):.4f}, mean best {S.max(1).mean():.4f}, "
              f"coarse-only margin median {np.median(margin(res['full', k][2])) if k != 'max' else float('nan'):.4f}; "
              f"hungarian split A vs B {np.mean(m['half_a'] == m['half_b']):.4f}")
    # source used for the final mapping: art, sprites, or max (better of the two per pair)
    src = sys.argv[1] if len(sys.argv) > 1 else "max"
    print("final source:", src)
    comb = {t: res[t, src][0] for t in tp}
    maps = {t: assign(comb[t]) for t in tp}
    greedy = {t: comb[t].argmax(1) + 1 for t in tp}
    for name, mp in (("hungarian", maps), ("argmax", greedy)):
        print(f"{name}: split-half agreement A vs B {np.mean(mp["half_a"] == mp["half_b"]):.4f}, "
              f"A vs full {np.mean(mp["half_a"] == mp["full"]):.4f}, B vs full {np.mean(mp["half_b"] == mp["full"]):.4f}")
    for k in ("art", "sprites", "max"):
        m = assign(res["full", k][0])
        print(f"full {k} vs final hungarian agreement {np.mean(m == maps['full']):.4f}")
    S = comb["full"]; dex = maps["full"]
    mg = margin(S)
    print("full argmax == hungarian", np.mean(greedy["full"] == dex))
    print("margin quantiles (5,25,50,75,95):", np.round(np.quantile(mg, [.05, .25, .5, .75, .95]), 4))
    print("best-source counts (art wins, sprite wins):",
          int((res["full", "art"][0][np.arange(1025), dex - 1] >= res["full", "sprites"][0][np.arange(1025), dex - 1]).sum()),
          int((res["full", "art"][0][np.arange(1025), dex - 1] < res["full", "sprites"][0][np.arange(1025), dex - 1]).sum()))
    stable = (maps["half_a"] == dex) & (maps["half_b"] == dex)
    np.savez(K + "mapping2.npz", anon=np.arange(1, 1026), dex=dex, score=S.astype(np.float32), margin=mg.astype(np.float32),
             split_a=maps["half_a"], split_b=maps["half_b"], stable=stable)
    # visual check: anon template, then art and sprite of the assigned dex in the best pose
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(1025, 30, replace=False))
    tiles = []
    for a in pick:
        d = dex[a] - 1
        row = [tp["full"][a]]
        for k in ("art", "sprites"):
            ang, fl = POSES[res["full", k][1][a, d]]
            c = torch.full((1,), (C - 1) / 2)
            g = grid_for(c, c, torch.ones(1), [ang], [fl], C)
            row.append(F.grid_sample(torch.as_tensor(masks[k][d])[None, None], g, align_corners=False)[0, 0].numpy())
        tiles.append(np.concatenate(row, 1))
    grid = np.concatenate([np.concatenate(tiles[i:i + 10], 0) for i in range(0, 30, 10)], 1)
    Image.fromarray((grid.clip(0, 1) * 255).astype(np.uint8)).resize((grid.shape[1] * 2, grid.shape[0] * 2)).save(K + "map2_check.png")
    print("check ids (anon->dex):", [(int(a + 1), int(dex[a])) for a in pick])
    log = open(K + "synth.log").read().splitlines() if os.path.exists(K + "synth.log") else []
    if not any(l.startswith("median margin") for l in log):
        print("mapping.npz comparison not available: synth.log has no 'median margin' line yet")
    else:
        o = np.load(K + "mapping.npz")
        od = np.zeros(1025, int); od[o["anon"] - 1] = o["dex"]
        agree = od == dex
        print(f"agreement with mapping.npz {agree.mean():.4f}; among split-stable ids {agree[stable].mean():.4f} (n={stable.sum()})")
        bad = np.where(~agree)[0]
        print("disagree (anon, mine, theirs, my margin):", [(int(a + 1), int(dex[a]), int(od[a]), round(float(mg[a]), 3)) for a in bad])


if __name__ == "__main__":
    main()
