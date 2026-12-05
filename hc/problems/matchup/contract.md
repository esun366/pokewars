`solution.py` must define:

```python
def fit(data_dir: str) -> "numpy.ndarray":
    """Return a float array of shape (1026, 1026): T[a, b] is the predicted score of a battle
    with Pokemon a first and Pokemon b second, for anonymous ids 1..1025 (row and column 0 unused)."""
```

Requirements:

- read inputs only from `data_dir` (see description.md for the files)
- values must be finite; they are clipped to [0, 10] before scoring
- a CUDA GPU (RTX 3070, 8 GB) is available via torch; the whole fit must finish in 900 seconds
- do not use the network or write outside the working directory
