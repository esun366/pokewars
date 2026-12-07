import numpy as np, os
from PIL import Image
c = np.load("cache.npz"); mp = np.load("mapping.npz"); dex = dict(zip(mp["anon"], mp["dex"]))
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]])
V = ["art", "sprites", "v_back", "v_home", "v_showdown", "v_bw", "v_xy", "v_plat", "v_em"]
def sil(d, i):
    p = next((f"ext/{d}/{i}.{e}" for e in ("png", "gif") if os.path.exists(f"ext/{d}/{i}.{e}") and os.path.getsize(f"ext/{d}/{i}.{e}")), None)
    if p is None: return np.full((32, 32), 128, np.uint8)
    im = Image.open(p).convert("RGBA"); im = im.crop(im.getbbox()); w, h = im.size; s = max(w, h)
    sq = Image.new("RGBA", (s, s), (255, 255, 255, 0)); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    bg = Image.new("RGBA", sq.size, (255, 255, 255, 255)); bg.alpha_composite(sq)
    return np.array(bg.convert("L").resize((32, 32), Image.LANCZOS))
rows = []
for a in (77, 300, 512, 1000):
    ix = np.unique(img_ids[ids == a])[:6]
    rows.append(np.concatenate([sil(d, dex[a]) for d in V] + [np.zeros((32, 4), np.uint8)] + list(c["imgs"][ix]), 1))
Image.fromarray(np.concatenate(rows, 0)).resize((rows[0].shape[1] * 3, 4 * 32 * 3), Image.NEAREST).save("look5.png")
print("columns:", V, "then 6 real")
