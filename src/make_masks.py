# alpha masks of pokeapi sprite sets, cropped to the silhouette, padded square, 64x64 (small enough to upload)
# the real images come from official artwork and home renders (+ home female forms); front sprites do not match (fable_notes.md round 7)
import os, sys, numpy as np
from PIL import Image
out, lab, src = [], [], []
# usage: make_masks.py [out.npz] [source dirs under ext/ ...]; default: the three sets first assumed
OUT = sys.argv[1] if len(sys.argv) > 1 else "masks.npz"
DIRS = sys.argv[2:] or ["art", "v_home", "sprites"]
for s, d in enumerate(DIRS):
    for i in range(1, 1026):
        p = f"ext/{d}/{i}.png"
        if not (os.path.exists(p) and os.path.getsize(p)): continue
        im = Image.open(p).convert("RGBA"); a = im.split()[3]; bb = a.getbbox()
        if bb is None: continue
        a = a.crop(bb); w, h = a.size; m = max(w, h)
        sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2))
        out.append(np.array(sq.resize((64, 64), Image.LANCZOS))); lab.append(i - 1); src.append(s)
np.savez_compressed(OUT, mask=np.stack(out), dex0=np.array(lab), source=np.array(src))
print("masks", len(out), "per source", np.bincount(src))
