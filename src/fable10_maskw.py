# per-mask render weights so every species gets the same share of renders (species have 2 to 129 silhouettes): for HARD= in classify.py
import sys, numpy as np
z = np.load(sys.argv[1]); n = np.bincount(z["dex0"], minlength=1025); w = 1.0 / n[z["dex0"]]; np.save(sys.argv[2], (w / w.sum()).astype(np.float32))
print("masks", len(w), "species", (n > 0).sum(), "most silhouettes:", [(int(d) + 1, int(n[d])) for d in np.argsort(-n)[:8]])
