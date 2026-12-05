import csv
import json
import os
import time
import numpy as np
from PIL import Image

REPO = "CS3780-5780-Fa26-Pokewars"
OUT = "pokewars_sol/cache"
os.makedirs(OUT, exist_ok=True)


def load_images_to_array(paths, desc):
    t0 = time.time()
    n = len(paths)
    arr = np.empty((n, 32, 32), dtype=np.uint8)
    for i, rel in enumerate(paths):
        arr[i] = np.asarray(Image.open(os.path.join(REPO, rel)), dtype=np.uint8)
    print(f"Loaded {n} {desc} images into {arr.shape} uint8 in {time.time() - t0:.2f}s")
    return arr


def main():
    t0 = time.time()
    lab_rows = []
    unlab_rows = []
    lab_img_to_pid = {}
    unlab_img_set = set()

    with open(os.path.join(REPO, "train.csv")) as f:
        for r in csv.DictReader(f):
            im1, id1, im2, id2, res = (
                r["noisy_image1"],
                r["pokemon_id1"],
                r["noisy_image2"],
                r["pokemon_id2"],
                float(r["result"]),
            )
            if id1 != "":
                p1, p2 = int(id1) - 1, int(id2) - 1
                lab_rows.append((im1, p1, im2, p2, res))
                lab_img_to_pid[im1] = p1
                lab_img_to_pid[im2] = p2
            else:
                unlab_rows.append((im1, im2, res))
                unlab_img_set.add(im1)
                unlab_img_set.add(im2)

    test_rows = []
    test_img_set = set()
    with open(os.path.join(REPO, "test.csv")) as f:
        for r in csv.DictReader(f):
            im1, im2 = r["noisy_image1"], r["noisy_image2"]
            test_rows.append((im1, im2))
            test_img_set.add(im1)
            test_img_set.add(im2)

    lab_paths = sorted(lab_img_to_pid.keys())
    unlab_paths = sorted(unlab_img_set)
    test_paths = sorted(test_img_set)

    lab_path_to_idx = {p: i for i, p in enumerate(lab_paths)}
    unlab_path_to_idx = {p: i for i, p in enumerate(unlab_paths)}
    test_path_to_idx = {p: i for i, p in enumerate(test_paths)}

    lab_img_pids = np.array([lab_img_to_pid[p] for p in lab_paths], dtype=np.int16)

    lab_pair_img1 = np.array([lab_path_to_idx[r[0]] for r in lab_rows], dtype=np.int32)
    lab_pair_pid1 = np.array([r[1] for r in lab_rows], dtype=np.int16)
    lab_pair_img2 = np.array([lab_path_to_idx[r[2]] for r in lab_rows], dtype=np.int32)
    lab_pair_pid2 = np.array([r[3] for r in lab_rows], dtype=np.int16)
    lab_pair_y = np.array([r[4] for r in lab_rows], dtype=np.float32)

    unlab_pair_img1 = np.array([unlab_path_to_idx[r[0]] for r in unlab_rows], dtype=np.int32)
    unlab_pair_img2 = np.array([unlab_path_to_idx[r[1]] for r in unlab_rows], dtype=np.int32)
    unlab_pair_y = np.array([r[2] for r in unlab_rows], dtype=np.float32)

    test_pair_img1 = np.array([test_path_to_idx[r[0]] for r in test_rows], dtype=np.int32)
    test_pair_img2 = np.array([test_path_to_idx[r[1]] for r in test_rows], dtype=np.int32)

    # Disjoint Train / Dev-Val / Untouched Lockbox:
    # Step 1: Partition unique labeled images per class into train_img / dev_img / lock_img
    # so Dev-Val and Lockbox have 100% disjoint images from Train AND from each other!
    # Wait: if we pick ~10k dev pairs and ~10k lockbox pairs first, an image might appear
    # in both dev pairs and lockbox pairs. Instead, let's partition images by class:
    # ~74% train images, ~13% dev images, ~13% lockbox images -> then pairs whose BOTH images
    # fall in dev_imgs give ~0.13^2 * 184800 ≈ 3,100 pairs (a bit small).
    # Better: assign each image to one of {train, dev, lock} or greedily select disjoint-image
    # dev pairs (~10,000) and lockbox pairs (~10,000) so:
    # - dev_imgs, lock_imgs, train_imgs are 100% mutually disjoint!
    # - dev_pairs, lock_pairs, train_pairs are 100% mutually disjoint!
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(lab_rows))

    img_owner = np.zeros(len(lab_paths), dtype=np.int8)  # 0=train, 1=dev, 2=lock
    dev_pair_list = []
    lock_pair_list = []
    n_target = 10000

    for idx in perm:
        i1 = lab_pair_img1[idx]
        i2 = lab_pair_img2[idx]
        o1, o2 = img_owner[i1], img_owner[i2]
        if len(dev_pair_list) < n_target:
            if (o1 in (0, 1)) and (o2 in (0, 1)):
                img_owner[i1] = 1
                img_owner[i2] = 1
                dev_pair_list.append(idx)
        elif len(lock_pair_list) < n_target:
            if (o1 in (0, 2)) and (o2 in (0, 2)):
                img_owner[i1] = 2
                img_owner[i2] = 2
                lock_pair_list.append(idx)
        else:
            break

    dev_pair_idx = np.sort(np.array(dev_pair_list, dtype=np.int32))
    lock_pair_idx = np.sort(np.array(lock_pair_list, dtype=np.int32))
    is_holdout_pair = np.zeros(len(lab_rows), dtype=bool)
    is_holdout_pair[dev_pair_idx] = True
    is_holdout_pair[lock_pair_idx] = True
    train_pair_idx = np.where(~is_holdout_pair)[0].astype(np.int32)

    train_img_idx = np.where(img_owner == 0)[0].astype(np.int32)
    dev_img_idx = np.where(img_owner == 1)[0].astype(np.int32)
    lock_img_idx = np.where(img_owner == 2)[0].astype(np.int32)

    # Strict leak assertions
    assert len(set(train_img_idx) & set(dev_img_idx)) == 0
    assert len(set(train_img_idx) & set(lock_img_idx)) == 0
    assert len(set(dev_img_idx) & set(lock_img_idx)) == 0
    assert len(set(train_pair_idx) & set(dev_pair_idx)) == 0
    assert len(set(train_pair_idx) & set(lock_pair_idx)) == 0
    assert len(set(dev_pair_idx) & set(lock_pair_idx)) == 0
    assert np.all(img_owner[lab_pair_img1[dev_pair_idx]] == 1)
    assert np.all(img_owner[lab_pair_img2[dev_pair_idx]] == 1)
    assert np.all(img_owner[lab_pair_img1[lock_pair_idx]] == 2)
    assert np.all(img_owner[lab_pair_img2[lock_pair_idx]] == 2)

    tr_pids, tr_counts = np.unique(lab_img_pids[train_img_idx], return_counts=True)
    assert len(tr_pids) == 1025, f"Missing classes in train_img_idx: {len(tr_pids)}"

    meta = {
        "n_classes": 1025,
        "lb_const": 4.382900214041612,
        "n_lab_imgs": len(lab_paths),
        "n_unlab_imgs": len(unlab_paths),
        "n_test_imgs": len(test_paths),
        "n_train_imgs": int(len(train_img_idx)),
        "n_dev_imgs": int(len(dev_img_idx)),
        "n_lock_imgs": int(len(lock_img_idx)),
        "min_train_imgs_per_class": int(tr_counts.min()),
        "max_train_imgs_per_class": int(tr_counts.max()),
        "n_train_pairs": int(len(train_pair_idx)),
        "n_dev_pairs": int(len(dev_pair_idx)),
        "n_lock_pairs": int(len(lock_pair_idx)),
        "n_unlab_pairs": int(len(unlab_rows)),
        "n_test_pairs": int(len(test_rows)),
    }
    print("Split summary:", json.dumps(meta, indent=2))

    lab_imgs = load_images_to_array(lab_paths, "labeled train")
    unlab_imgs = load_images_to_array(unlab_paths, "unlabeled train")
    test_imgs = load_images_to_array(test_paths, "test")

    np.save(os.path.join(OUT, "lab_imgs.npy"), lab_imgs)
    np.save(os.path.join(OUT, "unlab_imgs.npy"), unlab_imgs)
    np.save(os.path.join(OUT, "test_imgs.npy"), test_imgs)

    np.savez(
        os.path.join(OUT, "split_and_pairs.npz"),
        lab_img_pids=lab_img_pids,
        lab_pair_img1=lab_pair_img1,
        lab_pair_pid1=lab_pair_pid1,
        lab_pair_img2=lab_pair_img2,
        lab_pair_pid2=lab_pair_pid2,
        lab_pair_y=lab_pair_y,
        unlab_pair_img1=unlab_pair_img1,
        unlab_pair_img2=unlab_pair_img2,
        unlab_pair_y=unlab_pair_y,
        test_pair_img1=test_pair_img1,
        test_pair_img2=test_pair_img2,
        train_pair_idx=train_pair_idx,
        dev_pair_idx=dev_pair_idx,
        lock_pair_idx=lock_pair_idx,
        train_img_idx=train_img_idx,
        dev_img_idx=dev_img_idx,
        lock_img_idx=lock_img_idx,
    )
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"All caches saved to {OUT} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
