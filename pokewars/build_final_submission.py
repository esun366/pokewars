import csv
import os
import time
import numpy as np
import torch

from pokewars_sol.eval_harness import (
    CACHE,
    REPO,
    predict_expected_scores,
    write_and_verify_submission,
)
from pokewars_sol.infer_and_pseudo import predict_logits_tta
from pokewars_sol.train_vision import build_vision_model


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    test_imgs = np.load(os.path.join(CACHE, "test_imgs.npy"))
    split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    p1 = split["test_pair_img1"]
    p2 = split["test_pair_img2"]

    print(f"Running 16v TTA on {len(test_imgs)} test images using {dev}...", flush=True)

    t1 = time.time()
    m_cn = build_vision_model("convnext", widths=(48, 96, 192, 384), dropout=0.0).to(dev)
    m_cn.load_state_dict(
        torch.load("pokewars_sol/artifacts/v_full_convnext_e30.pt", map_location=dev, weights_only=True)
    )
    lg_cn = predict_logits_tta(m_cn, test_imgs, dev, batch_size=512, tta_mode="16v")
    del m_cn
    if dev.type == "mps":
        torch.mps.empty_cache()
    print(f"  Full ConvNeXt32 16v TTA done in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    m_se = build_vision_model("rn9_se", widths=(64, 128, 256, 512), dropout=0.0).to(dev)
    m_se.load_state_dict(
        torch.load("pokewars_sol/artifacts/v_full_rn9se_w64_e35.pt", map_location=dev, weights_only=True)
    )
    lg_se = predict_logits_tta(m_se, test_imgs, dev, batch_size=512, tta_mode="16v")
    del m_se
    if dev.type == "mps":
        torch.mps.empty_cache()
    print(f"  Full ResNet9-SE 16v TTA done in {time.time() - t2:.1f}s", flush=True)

    lg_ens = 0.60 * lg_cn + 0.40 * lg_se
    del lg_cn, lg_se

    M_full = np.load("pokewars_sol/artifacts/m_full_bag5.npy")
    preds = predict_expected_scores(lg_ens, p1, p2, M_full, temp=0.80, batch_size=8192)
    out_path = "pokewars_sol/submission_final.csv"
    write_and_verify_submission(preds, out_path)

    # Extra strict format & distribution audit
    with open(os.path.join(REPO, "sample_submission.csv")) as f:
        sample_ids = [r["row_id"] for r in csv.DictReader(f)]
    with open(out_path) as f:
        sub_rows = list(csv.DictReader(f))
    assert len(sub_rows) == 80000
    assert [r["row_id"] for r in sub_rows] == sample_ids, "Row ID order mismatch!"
    vals = np.array([float(r["result"]) for r in sub_rows], dtype=np.float64)
    assert np.isfinite(vals).all() and vals.min() >= 0.0 and vals.max() <= 10.0

    # Compare against tracer bullet submission
    with open("pokewars_sol/submission_tracer.csv") as f:
        tr_vals = np.array([float(r["result"]) for r in csv.DictReader(f)], dtype=np.float64)
    corr = float(np.corrcoef(vals, tr_vals)[0, 1])
    qs = np.quantile(vals, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    print(f"Audit PASSED: exact row_id match, corr_with_tracer={corr:.4f}")
    print(f"Quantiles [0, .1, .25, .5, .75, .9, 1]: {np.round(qs, 4)}")
    print(f"Total inference time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
