# images from pseudo-labeled train rows, with their inferred ids, for classify.py's extra arg
import sys, numpy as np
c = np.load("cache.npz"); p = np.load(sys.argv[1]); minw = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
u = np.where(c["id1"] < 0)[0]
# pipeline.py pseudo keeps rows in order; recover which unlabeled rows were kept via their scores
rows = p["rows"] if "rows" in p.files else None
assert rows is not None, "pseudo file lacks row indices; rerun pipeline.py pseudo"
keep = p["w"] >= minw
img = np.concatenate([c["tr1"][rows[keep]], c["tr2"][rows[keep]]]); ids = np.concatenate([p["a"][keep], p["b"][keep]])
img, k = np.unique(img, return_index=True); ids = ids[k]
print("pseudo images", len(img), "at weight >=", minw)
np.savez(sys.argv[2], img=img, id=ids)
