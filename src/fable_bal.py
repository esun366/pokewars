# does a known per-id image count fix classifier errors? simulate on the held-out images with their true counts
# as capacities (the unlabeled pool has exactly 67 images per id), using sinkhorn-style scaling of the probs
import sys, numpy as np
S = sys.argv[1]; c = np.load("cache.npz"); lab = c["id1"] >= 0
img_id = -np.ones(len(c["imgs"]), int); img_id[c["tr1"][lab]] = c["id1"][lab]; img_id[c["tr2"][lab]] = c["id2"][lab]
H = np.load(S + "/hold_probs.npz"); hold = H["hold"]; true = img_id[hold]
P = ((H["m0"].astype(np.float64) + H["m1"] + H["m2"]) / 3)[:, 1:] + 1e-9; cap = np.bincount(true, minlength=1026)[1:].astype(float)
print("argmax acc %.4f" % ((P.argmax(1) + 1) == true).mean())
for sharp in (1, 2, 4):
    Q = P ** sharp; u = np.ones(1025)
    for it in range(300):
        R = Q * u; R /= R.sum(1, keepdims=True); u *= (cap + 1e-9) / (R.sum(0) + 1e-9)
    R = Q * u; R /= R.sum(1, keepdims=True)
    print("sharp %d: capacity-scaled argmax acc %.4f (mean capacity %.1f per id)" % (sharp, ((R.argmax(1) + 1) == true).mean(), cap.mean()))
# bigger pools make the constraint stronger: emulate capacity 67 by using only ids in a random 23% subset as a closed world
