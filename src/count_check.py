# is each species' total number of row appearances (train labeled + unlabeled + test) fixed by design?
import numpy as np
c = np.load("cache.npz"); lab = c["id1"] >= 0; r6 = np.load("pseudo_r6.npz")
lab_n = np.bincount(np.concatenate([c["id1"][lab], c["id2"][lab]]), minlength=1026)[1:]
img2id = np.full(len(c["imgs"]), -1); img2id[r6["img"]] = r6["id"]
# images with no confident label: fill from a local model's argmax
P = np.load("probs_s0_split.npz")["P"]; miss = img2id < 0; img2id[miss] = P[miss].argmax(1)
u = ~lab
un_n = np.bincount(np.concatenate([img2id[c["tr1"][u]], img2id[c["tr2"][u]]]), minlength=1026)[1:]
te_n = np.bincount(np.concatenate([img2id[c["te1"]], img2id[c["te2"]]]), minlength=1026)[1:]
tot = lab_n + un_n + te_n
for name, v in (("labeled slots", lab_n), ("unlabeled slots", un_n), ("test slots", te_n), ("train slots", lab_n + un_n), ("all slots", tot)):
    print(f"{name:16s} mean {v.mean():7.2f}  std {v.std():6.2f}  min {v.min()}  max {v.max()}")
print("corr(train slots, test slots)", np.corrcoef(lab_n + un_n, te_n)[0, 1].round(3))
# distinct images per id, same breakdown
lab_img = np.unique(np.stack([np.concatenate([c["tr1"][lab], c["tr2"][lab]]), np.concatenate([c["id1"][lab], c["id2"][lab]])], 1), axis=0)
te_img = np.unique(np.concatenate([c["te1"], c["te2"]]))
ti = np.bincount(img2id[te_img], minlength=1026)[1:]
print("test images per id: mean", ti.mean().round(2), "std", ti.std().round(2), "; 157 labeled + 67 unlabeled + test:", (224 + ti).std().round(2))
