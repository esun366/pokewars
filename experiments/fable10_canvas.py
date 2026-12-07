# did the generator use the uncropped source canvas? if so the fitted object size follows the share of the canvas the sprite fills
# usage: fable10_canvas.py INV_REAL.npz DL_DIR
import sys, os, numpy as np
from PIL import Image
A = np.load(sys.argv[1]); R, cols, dex0 = A["R"], list(A["cols"]), A["dex0"]; D = sys.argv[2]; mz = dict(np.load("fable10_masks.npz")); ci = cols.index
def path(row):
    s, nm = mz["source"][row], str(mz["name"][row]); return {0: f"ext/art/{nm}.png", 1: f"ext/v_home/{nm}.png", 2: f"{D}/female/{nm}.png", 3: f"{D}/art_f/{nm}.png", 4: f"{D}/home_f/{nm}.png"}[s]
fill, off, sz, src, good, tx, ty, ang, fl = [], [], [], [], [], [], [], [], []
for i in range(len(R)):
    rows = np.where(mz["dex0"] == dex0[i])[0]; row = rows[int(R[i, ci("mask")]) % len(rows)]; im = Image.open(path(row)).convert("RGBA"); bb = im.split()[3].getbbox(); W, H = im.size
    fill.append(max(bb[2] - bb[0], bb[3] - bb[1]) / max(W, H)); off.append((((bb[0] + bb[2]) / 2 - W / 2) / W, ((bb[1] + bb[3]) / 2 - H / 2) / H)); sz.append(np.sqrt(R[i, ci("sx")] * R[i, ci("sy")])); src.append(mz["source"][row]); good.append(R[i, ci("ncc")] > 0.85)
fill, sz, src, good, off = map(np.array, (fill, sz, src, good, off)); q = lambda v: np.round(np.quantile(v, [.05, .25, .5, .75, .95]), 3)
print("good fits", good.sum(), "canvas fill quantiles", q(fill[good]), "by source", [(int(s), round(float(np.median(fill[good & (src == s)])), 3)) for s in np.unique(src)])
for s in np.unique(src):
    m = good & (src == s)
    if m.sum() > 30: print("source %d: n %d corr(log size, log fill) %.3f; sd of log size %.3f; sd of log(size / fill) %.3f; median size %.3f" % (s, m.sum(), np.corrcoef(np.log(sz[m]), np.log(fill[m]))[0, 1], np.log(sz[m]).std(), np.log(sz[m] / fill[m]).std(), np.median(sz[m])))
print("bbox centre offset in the canvas (fraction), |x| and |y| quantiles:", q(np.abs(off[good, 0])), q(np.abs(off[good, 1])))
