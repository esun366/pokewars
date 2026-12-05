# local test set that mimics kaggle: labeled rows whose images the classifier never trains on
# and whose pairs the matchup model never trains on; writes split.npz
import numpy as np
c = np.load("cache.npz"); lab = np.where(c["id1"] >= 0)[0]
test_rows = np.sort(np.random.RandomState(42).choice(lab, 8000, replace=False))
hold_img = np.unique(np.concatenate([c["tr1"][test_rows], c["tr2"][test_rows]]))
n_lab_img = len(np.unique(np.concatenate([c["tr1"][lab], c["tr2"][lab]])))
print("test rows", len(test_rows), "held images", len(hold_img), "of", n_lab_img, "labeled images")
np.savez("split.npz", test_rows=test_rows, hold_img=hold_img)
