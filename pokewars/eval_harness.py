import csv
import json
import os
import time
import numpy as np

CACHE = "pokewars_sol/cache"
REPO = "CS3780-5780-Fa26-Pokewars"
LB_CONST = 4.382900214041612
LOG_PATH = "pokewars_sol/experiments.jsonl"


def rmse_and_score(y_true, y_pred):
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 10.0)
    y_true = np.asarray(y_true, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    score = float(100.0 * (1.0 - rmse / LB_CONST))
    return rmse, score


def softmax_np(logits, temp=1.0):
    z = logits.astype(np.float64) / temp
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def eval_vision_logits(val_logits, val_targets, temps=(0.7, 0.85, 1.0, 1.15, 1.3)):
    preds = val_logits.argmax(axis=1)
    top1 = float((preds == val_targets).mean())
    top5_idx = np.argpartition(val_logits, -5, axis=1)[:, -5:]
    top5 = float(np.any(top5_idx == val_targets[:, None], axis=1).mean())

    best_nll = 1e9
    best_t = 1.0
    for t in temps:
        probs = softmax_np(val_logits, temp=t)
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(val_targets)), val_targets], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = t
    probs_raw = softmax_np(val_logits, temp=1.0)
    raw_nll = float(-np.mean(np.log(np.clip(probs_raw[np.arange(len(val_targets)), val_targets], 1e-12, 1.0))))
    return {
        "top1": round(top1, 5),
        "top5": round(top5, 5),
        "nll_raw": round(raw_nll, 5),
        "nll_cal": round(best_nll, 5),
        "best_nll_temp": best_t,
    }


def eval_matchup_matrix(M, which="dev", split=None):
    assert which in ("dev", "lock")
    if split is None:
        split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    vp = split[f"{which}_pair_idx"]
    p1 = split["lab_pair_pid1"][vp]
    p2 = split["lab_pair_pid2"][vp]
    y = split["lab_pair_y"][vp]
    pred = M[p1, p2]
    rmse, score = rmse_and_score(y, pred)
    return {f"{which}_oracle_rmse": round(rmse, 5), f"{which}_oracle_score": round(score, 3)}


def eval_end_to_end(img_logits, M, which="dev", split=None, temps=(0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5), fixed_temp=None):
    assert which in ("dev", "lock")
    if split is None:
        split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    img_idx = split[f"{which}_img_idx"]
    img_to_pos = np.full(int(split["lab_img_pids"].shape[0]), -1, dtype=np.int32)
    img_to_pos[img_idx] = np.arange(len(img_idx), dtype=np.int32)

    vp = split[f"{which}_pair_idx"]
    pos1 = img_to_pos[split["lab_pair_img1"][vp]]
    pos2 = img_to_pos[split["lab_pair_img2"][vp]]
    assert (pos1 >= 0).all() and (pos2 >= 0).all()
    y = split["lab_pair_y"][vp]

    M64 = np.asarray(M, dtype=np.float64)
    arg1 = img_logits[pos1].argmax(axis=1)
    arg2 = img_logits[pos2].argmax(axis=1)
    hard_rmse, hard_score = rmse_and_score(y, M64[arg1, arg2])

    if fixed_temp is not None:
        probs = softmax_np(img_logits, temp=fixed_temp)
        expected = np.sum((probs[pos1] @ M64) * probs[pos2], axis=1)
        r, s = rmse_and_score(y, expected)
        return {
            f"{which}_hard_rmse": round(hard_rmse, 5),
            f"{which}_hard_score": round(hard_score, 3),
            f"{which}_e2e_rmse": round(r, 5),
            f"{which}_e2e_score": round(s, 3),
            "temp": fixed_temp,
        }

    best_rmse = 1e9
    best_score = -1e9
    best_t = 1.0
    raw_rmse, raw_score = None, None
    for t in temps:
        probs = softmax_np(img_logits, temp=t)
        expected = np.sum((probs[pos1] @ M64) * probs[pos2], axis=1)
        r, s = rmse_and_score(y, expected)
        if abs(t - 1.0) < 1e-9:
            raw_rmse, raw_score = r, s
        if r < best_rmse:
            best_rmse, best_score, best_t = r, s, t

    return {
        f"{which}_hard_rmse": round(hard_rmse, 5),
        f"{which}_hard_score": round(hard_score, 3),
        f"{which}_e2e_raw_rmse": round(raw_rmse, 5) if raw_rmse is not None else None,
        f"{which}_e2e_raw_score": round(raw_score, 3) if raw_score is not None else None,
        f"{which}_e2e_cal_rmse": round(best_rmse, 5),
        f"{which}_e2e_cal_score": round(best_score, 3),
        "best_e2e_temp": best_t,
    }


def predict_expected_scores(img_logits, pair_img1, pair_img2, M, temp=1.0, batch_size=8192):
    M64 = np.asarray(M, dtype=np.float64)
    n = len(pair_img1)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        p1 = softmax_np(img_logits[pair_img1[start:end]], temp=temp)
        p2 = softmax_np(img_logits[pair_img2[start:end]], temp=temp)
        out[start:end] = np.sum((p1 @ M64) * p2, axis=1)
    return np.clip(out, 0.0, 10.0)


def write_and_verify_submission(preds, out_path):
    preds = np.clip(np.asarray(preds, dtype=np.float64), 0.0, 10.0)
    assert preds.shape == (80000,), f"Expected 80000 preds, got {preds.shape}"
    assert np.isfinite(preds).all(), "Non-finite predictions found"

    sample_path = os.path.join(REPO, "sample_submission.csv")
    row_ids = []
    with open(sample_path) as f:
        for r in csv.DictReader(f):
            row_ids.append(r["row_id"])
    assert len(row_ids) == 80000

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "result"])
        for rid, val in zip(row_ids, preds):
            w.writerow([rid, f"{val:.6f}"])

    with open(out_path) as f:
        lines = f.readlines()
    assert len(lines) == 80001, f"Expected 80001 lines, got {len(lines)}"
    assert lines[0].strip() == "row_id,result"
    print(
        f"Verified submission {out_path}: 80,000 rows, "
        f"mean={preds.mean():.4f}, std={preds.std():.4f}, "
        f"min={preds.min():.4f}, max={preds.max():.4f}"
    )


def log_experiment(stage, name, metrics, notes=""):
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "name": name,
        "metrics": metrics,
        "notes": notes,
    }
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[LOG {stage}/{name}] {json.dumps(metrics)}")
