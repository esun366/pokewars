"""Step 1: call fit(data_dir) and save the table to table.npy."""
import os, sys
from pathlib import Path

# pip torch wheels on nixos need libstdc++ and the nvidia driver on the loader path
LIBS = "/nix/store/4xqn7w1bzyqq6sbdwsa2kq6718vj9f6g-gcc-16.2.0-lib/lib:/nix/store/chbc3fmijyvb0nb60llgvdd9x7m71lm3-zlib-1.4/lib:/run/opengl-driver/lib"
if LIBS not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = LIBS + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np

solution = Path(os.environ.get("HILLCLIMB_SOLUTION", "solution.py")).resolve()
sys.path.insert(0, str(solution.parent))
import solution as candidate

data_dir = "data" if Path("data").exists() else str(Path(__file__).resolve().parent / "data")
T = np.asarray(candidate.fit(data_dir), dtype=np.float32)
if T.shape != (1026, 1026) or not np.isfinite(T).all():
    print(f"fit must return a finite (1026, 1026) array, got {T.shape}", file=sys.stderr)
    raise SystemExit(1)
np.save("table.npy", T)
