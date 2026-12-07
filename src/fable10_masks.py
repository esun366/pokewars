# every silhouette the organizers used: all PNGs of pokeapi sprites other/official-artwork, other/home and other/home/female
# (1538 + 1530 + 104 = their 3,172). masks2.npz has the base art and home files; this adds alternate forms (ids > 10000), named
# variants (201-b, 676-heart, ...) and all female files, labeled with the base species. drop-in for SYNTH= (keys mask, dex0, source)
# usage: fable10_masks.py DL_DIR OUT.npz   DL_DIR holds art_f/ home_f/ (ids > 10000), art_n/ home_n/ (named), female/
# source: 0 art, 1 home, 2 home female, 3 art form, 4 home form, 5 art named, 6 home named
import sys, os, re, numpy as np, pandas as pd
from PIL import Image
D, OUT = sys.argv[1:3]; z = np.load("masks2.npz"); pk = pd.read_csv("ext/pokemon.csv"); sp = dict(zip(pk.id, pk.species_id)); keep = z["source"] < 2
mask, dex0, src, name = list(z["mask"][keep]), list(z["dex0"][keep]), list(z["source"][keep]), [str(d + 1) for d in z["dex0"][keep]]
for s, d in ((2, "female"), (3, "art_f"), (4, "home_f")) + (((5, "art_n"), (6, "home_n")) if len(sys.argv) > 3 else ()):  # named variants are not sources (unown letters score 0%), so they are off unless a third argument is given
    for f in sorted(os.listdir(f"{D}/{d}")):
        i = int(re.match(r"\d+", f).group()); p = f"{D}/{d}/{f}"
        if i not in sp or not os.path.getsize(p): print("skip", p); continue
        a = Image.open(p).convert("RGBA").split()[3]; bb = a.getbbox()
        if bb is None: print("empty", p); continue
        a = a.crop(bb); w, h = a.size; m = max(w, h); sq = Image.new("L", (m, m)); sq.paste(a, ((m - w) // 2, (m - h) // 2))
        mask.append(np.array(sq.resize((64, 64), Image.LANCZOS))); dex0.append(sp[i] - 1); src.append(s); name.append(f[:-4])
np.savez_compressed(OUT, mask=np.stack(mask), dex0=np.array(dex0), source=np.array(src), name=np.array(name))
print("masks", len(mask), "per source", np.bincount(src), "species with more than 2:", (np.bincount(dex0, minlength=1025) > 2).sum(), "max per species", np.bincount(dex0).max())
