"""Step 2: rmse of table.npy on the hidden pairs."""
import json, os, sys
from pathlib import Path
import numpy as np

try:
    T = np.load("table.npy")
except OSError as exc:
    print(f"no table.npy: {exc}", file=sys.stderr); raise SystemExit(1)
here = Path(__file__).resolve().parent
v = np.load(here / "hidden" / "val.npz")
p = np.clip(T[v["a"], v["b"]], 0, 10); err = p - v["y"]
rmse = float(np.sqrt((err ** 2).mean()))
big = np.abs(err) > 5
result = {"score": rmse, "report": {"share_of_mse_from_abs_err_over_5": float((err[big] ** 2).sum() / (err ** 2).sum()),
                                    "rmse_true_score_extreme(<1 or >9)": float(np.sqrt((err[(v["y"] < 1) | (v["y"] > 9)] ** 2).mean())),
                                    "rmse_true_score_middle(1..9)": float(np.sqrt((err[(v["y"] >= 1) & (v["y"] <= 9)] ** 2).mean()))}}
Path(os.environ.get("HILLCLIMB_RESULT", "result.json")).write_text(json.dumps(result))
print(f"val rmse {rmse:.5f}")
