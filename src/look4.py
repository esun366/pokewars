import numpy as np
from PIL import Image
c = np.load("cache.npz"); mp = np.load("mapping.npz"); dex = dict(zip(mp["anon"], mp["dex"]))
img_ids = np.concatenate([c["tr1"], c["tr2"]]); ids = np.concatenate([c["id1"], c["id2"]])
def sil(path):
    im = Image.open(path).convert("RGBA"); im = im.crop(im.getbbox()); w, h = im.size; s = max(w, h)
    sq = Image.new("RGBA", (s, s), (255, 255, 255, 0)); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    bg = Image.new("RGBA", sq.size, (255, 255, 255, 255)); bg.alpha_composite(sq)
    return np.array(bg.convert("L").resize((32, 32), Image.LANCZOS))
rows = []
for a in (5, 77, 300, 512, 900, 1000):
    ix = np.unique(img_ids[ids == a])[:8]
    rows.append(np.concatenate([sil(f"ext/art/{dex[a]}.png"), sil(f"ext/sprites/{dex[a]}.png"), np.full((32, 4), 0, np.uint8)] + list(c["imgs"][ix]), 1))
Image.fromarray(np.concatenate(rows, 0)).resize((rows[0].shape[1] * 3, 6 * 32 * 3), Image.NEAREST).save("look4.png")
