import numpy as np
import pytest
import torch

from pokewars.net import MAX_SHIFT, augment, make_net, normalize, predict_probs, random_affine, tta_views
from pokewars.render import render_levels


def toy_masks(m=8):
    masks = torch.zeros(m, 1, 64, 64)
    for k in range(m):
        masks[k, 0, 16 + k : 48, 20 : 44 - k] = 1
    return masks


def test_render_levels_shape_range_and_seed():
    masks, weights = toy_masks(), torch.rand(8)
    torch.manual_seed(0)
    img, rows = render_levels(masks, 32, weights)
    assert img.shape == (32, 1, 32, 32) and rows.shape == (32,)
    assert img.min() >= 0 and img.max() <= 1
    assert rows.max() < len(masks)
    torch.manual_seed(0)
    again, _ = render_levels(masks, 32, weights)
    assert torch.equal(img, again)


@pytest.mark.parametrize("arch", ["resnet", "cnx"])
def test_make_net_forward_shape(arch):
    net = make_net(1026, arch, width=0.25, depth=1).eval()
    with torch.no_grad():
        assert net(torch.randn(4, 1, 32, 32)).shape == (4, 1026)


def test_make_net_rejects_unknown_arch():
    with pytest.raises(ValueError):
        make_net(10, "vit")


def test_tta_views_are_near16():
    x = normalize(torch.randint(0, 256, (3, 1, 32, 32)))
    views = tta_views(x)
    assert len(views) == 16 and all(v.shape == x.shape for v in views)
    assert torch.equal(views[0], x) and torch.equal(views[8], x.flip(3))


def test_augment_keeps_shape_and_pads_with_background():
    x = torch.full((5, 1, 32, 32), 1.5)  # PAD: a blank light image stays blank after warping
    out = augment(x, rot=30.0, scale=0.08)
    assert out.shape == x.shape
    torch.testing.assert_close(out, x)


def test_random_affine_ranges():
    torch.manual_seed(0)
    theta = random_affine(20000, rot=30.0, scale=0.08, flip_p=0.5, device="cpu")
    shift = theta[:, :, 2].abs()
    assert shift.max() <= MAX_SHIFT and shift.max() > 0.95 * MAX_SHIFT
    log_zoom = -0.5 * torch.log(torch.linalg.det(theta[:, :, :2]).abs())  # |det| = 1 / zoom^2
    assert log_zoom.abs().max() <= 0.08 + 1e-6
    # log-uniform zoom: a quarter of the draws fall in the top quarter of the log range
    assert abs((log_zoom > 0.04).float().mean().item() - 0.25) < 0.02
    angle = torch.rad2deg(torch.atan2(theta[:, 1, 0] * theta[:, 0, 0].sign(), theta[:, 1, 1]))
    assert angle.abs().max() <= 30.0 + 1e-3


def test_predict_probs_rows_sum_to_one():
    net = make_net(12, "resnet", width=0.25, depth=1)
    imgs = torch.randint(0, 256, (6, 32, 32), dtype=torch.uint8)
    P = predict_probs(net, imgs, np.arange(6), batch=4)
    assert P.shape == (6, 12)
    torch.testing.assert_close(P.sum(1), torch.ones(6), atol=1e-2, rtol=0)
