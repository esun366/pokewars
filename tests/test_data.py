import numpy as np
import torch

from pokewars.data import N_IDS, labeled_images, load_probs, run_dir, seen_mask


def test_load_probs_averages_runs_and_sharpens(tmp_path):
    a, b = np.array([[0.0, 0.5, 0.5]]), np.array([[0.0, 1.0, 0.0]])
    for name, P in (("a", a), ("b", b)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "probs.npz", P=P)
    mean = (a + b) / 2  # (0, 0.75, 0.25)
    np.testing.assert_allclose(load_probs([tmp_path / "a", tmp_path / "b"], 2.0), mean**2 / (mean**2).sum())


def test_run_dir():
    assert run_dir("configs/convnext.toml", 271, full=False).as_posix() == "runs/convnext/271-split"


def toy_cache():
    return dict(
        tr1=np.array([0, 2, 4]), tr2=np.array([1, 3, 5]), id1=np.array([7, -1, 9]), id2=np.array([8, -1, 10])
    )


def test_seen_mask_marks_labeled_pairs_only():
    seen = seen_mask(toy_cache(), "cpu")
    assert seen.dtype == torch.bool and seen.shape == (N_IDS, N_IDS)
    assert seen[7, 8] and seen[9, 10] and seen.sum() == 2


def test_labeled_images():
    img, ids = labeled_images(toy_cache())
    assert dict(zip(img, ids, strict=True)) == {0: 7, 1: 8, 4: 9, 5: 10}
