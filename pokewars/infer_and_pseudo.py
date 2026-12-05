import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from pokewars_sol.eval_harness import CACHE, softmax_np
from pokewars_sol.fast_aug import IMG_MEAN, IMG_STD, make_tta_views, normalize_uint8


@torch.no_grad()
def make_multi_angle_tta_views(x_u8, angles_deg=(0, 45, 90, 135, 180, 225, 270, 315), hflip=True):
    """
    Deterministic multi-angle TTA. Uses exact 0-blur rot90 for multiples of 90 deg,
    and bilinear affine_grid for intermediate angles.
    """
    dev = x_u8.device
    x0 = normalize_uint8(x_u8)
    if x0.ndim == 3:
        x0 = x0.unsqueeze(1)
    B = x0.shape[0]
    base_list = [x0, torch.flip(x0, dims=(3,))] if hflip else [x0]
    views = []
    for base in base_list:
        for deg in angles_deg:
            d = deg % 360
            if d == 0:
                views.append(base)
            elif d == 90:
                views.append(torch.rot90(base, 1, dims=(2, 3)))
            elif d == 180:
                views.append(torch.rot90(base, 2, dims=(2, 3)))
            elif d == 270:
                views.append(torch.rot90(base, 3, dims=(2, 3)))
            else:
                rad = d * math.pi / 180.0
                c, s = math.cos(rad), math.sin(rad)
                theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=dev, dtype=torch.float32)
                theta = theta.unsqueeze(0).expand(B, 2, 3)
                grid = F.affine_grid(theta, base.size(), align_corners=False)
                views.append(F.grid_sample(base, grid, mode="bilinear", padding_mode="border", align_corners=False))
    return views


@torch.no_grad()
def predict_logits_tta(model, imgs_u8_cpu, device, batch_size=512, tta_mode="8v"):
    model.eval()
    n = len(imgs_u8_cpu)
    out = np.empty((n, 1025), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = torch.from_numpy(imgs_u8_cpu[s:e]).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if tta_mode == "1v":
                logits = model(normalize_uint8(xb).unsqueeze(1))
            elif tta_mode == "4v":
                views = make_tta_views(xb, n_views=4)
                logits = sum(model(v) for v in views) * (1.0 / len(views))
            elif tta_mode == "8v":
                views = make_tta_views(xb, n_views=8)
                logits = sum(model(v) for v in views) * (1.0 / len(views))
            elif tta_mode == "16v":
                views = make_multi_angle_tta_views(xb, angles_deg=(0, 45, 90, 135, 180, 225, 270, 315), hflip=True)
                logits = sum(model(v) for v in views) * (1.0 / len(views))
            else:
                raise ValueError(f"Unknown tta_mode: {tta_mode}")
        out[s:e] = logits.float().cpu().numpy()
    return out


def bayes_disambiguate_unlabeled(unlab_logits, M, temp=0.65, sigma=1.2, topk=10, conf_thresh=0.92):
    """
    Use true battle scores on the 79,200 unlabeled pairs to refine posteriors over
    the 68,675 unique unlabeled images via Bayes' rule:
        log P(i | x, battles) = log P_vis(i | x) + sum_{battles b} log sum_j P_vis(j | opp_b) N(y_b | M[i,j], sigma^2)
    Returns (selected_img_indices, pseudo_pids, stats_dict).
    """
    split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    im1 = split["unlab_pair_img1"]
    im2 = split["unlab_pair_img2"]
    y = split["unlab_pair_y"].astype(np.float64)

    n_imgs = len(unlab_logits)
    probs = softmax_np(unlab_logits, temp=temp)
    log_post = np.log(np.clip(probs, 1e-12, 1.0))

    # Top-k candidates per image for fast exact-like marginalization
    tk_idx = np.argpartition(probs, -topk, axis=1)[:, -topk:]
    tk_p = np.take_along_axis(probs, tk_idx, axis=1)
    tk_p = tk_p / np.clip(tk_p.sum(axis=1, keepdims=True), 1e-12, None)

    M64 = np.asarray(M, dtype=np.float64)
    inv_2sig2 = 0.5 / (sigma * sigma)

    # Accumulate log-likelihood from each battle onto both participating images
    n_pairs = len(y)
    bs = 4096
    for s in range(0, n_pairs, bs):
        e = min(s + bs, n_pairs)
        a = im1[s:e]
        b = im2[s:e]
        yb = y[s:e]

        ia = tk_idx[a]  # (B, K)
        pa = tk_p[a]
        ib = tk_idx[b]  # (B, K)
        pb = tk_p[b]

        # M_ab[n, ka, kb] = M[ia[n, ka], ib[n, kb]]
        M_ab = M64[ia[:, :, None], ib[:, None, :]]  # (B, K, K)
        ll = -inv_2sig2 * (yb[:, None, None] - M_ab) ** 2
        # For image a: log sum_kb pb[kb] exp(ll[ka, kb])
        ll_a = np.log(np.clip(np.sum(pb[:, None, :] * np.exp(ll - ll.max(axis=2, keepdims=True)), axis=2), 1e-30, None)) + ll.max(axis=2)
        # For image b: log sum_ka pa[ka] exp(ll[ka, kb])
        ll_b = np.log(np.clip(np.sum(pa[:, :, None] * np.exp(ll - ll.max(axis=1, keepdims=True)), axis=1), 1e-30, None)) + ll.max(axis=1)

        for n_i in range(e - s):
            log_post[a[n_i], ia[n_i]] += ll_a[n_i]
            log_post[b[n_i], ib[n_i]] += ll_b[n_i]

    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= post.sum(axis=1, keepdims=True)

    max_p = post.max(axis=1)
    pred_id = post.argmax(axis=1).astype(np.int16)
    vis_conf = probs.max(axis=1)
    vis_id = probs.argmax(axis=1)

    sel = np.where(max_p >= conf_thresh)[0].astype(np.int32)
    stats = {
        "n_total": int(n_imgs),
        "n_selected": int(len(sel)),
        "frac_selected": round(float(len(sel) / n_imgs), 4),
        "vis_ge_thresh": int((vis_conf >= conf_thresh).sum()),
        "flipped_by_battles": int((pred_id[sel] != vis_id[sel]).sum()),
    }
    return sel, pred_id[sel], post, stats
