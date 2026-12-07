# every ext source of given dex numbers as silhouettes, side by side
import sys, os, numpy as np
from PIL import Image
S = sys.argv[1]; rows = []
dirs = sorted(d for d in os.listdir("ext") if os.path.isdir("ext/" + d)); print(dirs)
for dx in sys.argv[2:]:
    r = []
    for d in dirs:
        p = None
        for ext in ("png", "gif"):
            if os.path.exists(f"ext/{d}/{dx}.{ext}") and os.path.getsize(f"ext/{d}/{dx}.{ext}"): p = f"ext/{d}/{dx}.{ext}"
        if p is None: r.append(np.full((66, 66), 128, np.uint8)); continue
        a = Image.open(p).convert("RGBA").split()[3]; a = a.crop(a.getbbox()); w, h = a.size; m = max(w, h); sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2))
        r.append(np.pad(255 - np.array(sq.resize((64, 64), Image.LANCZOS)), 1, constant_values=128))
    rows.append(np.concatenate(r, 1))
im = np.concatenate(rows, 0); Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.NEAREST).save(S + "/look_b.png")
