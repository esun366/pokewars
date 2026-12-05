import argparse
import os
import time
import numpy as np
import torch

from pokewars_sol.eval_harness import (
    CACHE,
    predict_expected_scores,
    write_and_verify_submission,
)
from pokewars_sol.train_vision import FastResNet9, predict_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision_ckpts", nargs="+", required=True)
    ap.add_argument("--widths", default="32,64,160,320")
    ap.add_argument("--matchup_mats", nargs="+", required=True)
    ap.add_argument("--tta", type=int, default=4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--out", default="pokewars_sol/submission.csv")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    widths = tuple(int(x) for x in args.widths.split(","))

    test_imgs = np.load(os.path.join(CACHE, "test_imgs.npy"))
    split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    p1 = split["test_pair_img1"]
    p2 = split["test_pair_img2"]

    logits_sum = None
    for ckpt in args.vision_ckpts:
        m = FastResNet9(widths=widths, n_classes=1025, dropout=0.0).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        lg = predict_logits(m, test_imgs, device, batch_size=512, tta_views=args.tta)
        logits_sum = lg if logits_sum is None else (logits_sum + lg)
    avg_logits = logits_sum / float(len(args.vision_ckpts))

    M = sum(np.load(mp) for mp in args.matchup_mats) / float(len(args.matchup_mats))
    preds = predict_expected_scores(avg_logits, p1, p2, M, temp=args.temp)
    write_and_verify_submission(preds, args.out)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
