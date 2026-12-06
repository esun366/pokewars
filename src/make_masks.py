# alpha masks of the three pokeapi sources the organizers' attribution points to: official artwork, home renders,
# front game sprites; cropped to the silhouette, padded square, 64x64; written to masks.npz (small enough to upload)
import os, numpy as np
from PIL import Image
out, lab, src = [], [], []
for s, d in enumerate(("art", "v_home", "sprites")):
    for i in range(1, 1026):
        p = f"ext/{d}/{i}.png"
        if not (os.path.exists(p) and os.path.getsize(p)): continue
        im = Image.open(p).convert("RGBA"); a = im.split()[3]; bb = a.getbbox()
        if bb is None: continue
        a = a.crop(bb); w, h = a.size; m = max(w, h)
        sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2))
        out.append(np.array(sq.resize((64, 64), Image.LANCZOS))); lab.append(i - 1); src.append(s)
np.savez_compressed("masks.npz", mask=np.stack(out), dex0=np.array(lab), source=np.array(src))
print("masks", len(out), "per source", np.bincount(src))
