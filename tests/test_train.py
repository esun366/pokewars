import json

import pytest
import torch

from pokewars.net import make_net
from pokewars.train import DONE, Recipe, WeightAverage, finished_run, make_optimizer


def test_finished_run_reuses_only_matching_finished_runs(tmp_path):
    out, settings = tmp_path / "run", dict(seed=1, full=False, sha256_pseudo="ab", lr=0.002)
    assert not finished_run(out, settings)
    out.mkdir()
    (out / "config.toml").write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items()))
    with pytest.raises(RuntimeError, match="completion marker"):
        finished_run(out, settings)
    (out / DONE).touch()
    assert finished_run(out, settings)
    with pytest.raises(RuntimeError, match="sha256_pseudo"):
        finished_run(out, settings | dict(sha256_pseudo="cd"))


def recipe(optimizer: str) -> Recipe:
    return Recipe(
        epochs=1, arch="cnx", width=0.25, depth=1, drop=0.0, optimizer=optimizer, lr=0.1,
        weight_decay=0.05, batch_size=8, label_smoothing=0.0, ema=0.9, rot=30.0, scale=0.08,
    )  # fmt: skip


def test_weight_average_starts_from_the_untrained_net():
    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    start = [p.detach().clone() for p in net.parameters()]
    ema = WeightAverage(net, 0.9)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
        net[1].running_mean.add_(1.0)
        net[1].num_batches_tracked.add_(5)
    for _ in range(3):
        ema.update(net)
    for avg, s in zip(ema.module.parameters(), start, strict=True):
        torch.testing.assert_close(avg, s + 1 - 0.9**3)  # e_k = p + (e_0 - p) * decay^k
    torch.testing.assert_close(ema.module[1].running_mean, torch.full((2,), 1 - 0.9**3))
    assert ema.module[1].num_batches_tracked == 5  # integer buffers are copied


def test_adamw_decays_only_conv_and_linear_weights():
    net = make_net(10, "cnx", width=0.25)
    decayed, undecayed = make_optimizer(net, recipe("adamw")).param_groups
    assert decayed["weight_decay"] == 0.05 and undecayed["weight_decay"] == 0.0
    assert all(p.ndim > 1 and p.shape[0] != 1 for p in decayed["params"])
    layer_scales = [m.g for m in net.modules() if hasattr(m, "g")]
    assert layer_scales and all(any(g is p for p in undecayed["params"]) for g in layer_scales)
    assert all(p.ndim == 1 for p in undecayed["params"] if p.shape[0] != 1)  # biases and norms


def test_sgd_decays_every_parameter():
    (group,) = make_optimizer(make_net(10, "resnet", width=0.25, depth=1), recipe("sgd")).param_groups
    assert group["weight_decay"] == 0.05 and group["nesterov"]
