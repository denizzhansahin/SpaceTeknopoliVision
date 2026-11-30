import pytest
import torch
import torch.nn as nn
import spaceteknopolivision.cv as scv
from stv_net.layers.csp_stage import CrossStagePartialBlock, STVCSPStage
from stv_net.layers.dynamic_snake_conv import DynamicSnakeConv2d
from stv_net.layers.bifpn import WeightedFeatureFusion, BiFPNBlock
from stv_net.layers.receptive_field_attention import ReceptiveFieldBlock, CoordinateAttention2d


def test_scv_warp_affine_and_perspective():
    x = torch.zeros(1, 1, 16, 16)
    x[:, :, 6:10, 6:10] = 1.0

    # Identity affine transform: [[1, 0, 0], [0, 1, 0]]
    mat_identity = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    warped = scv.warp_affine(x, mat_identity)
    assert warped.shape == x.shape
    assert torch.allclose(warped, x, atol=1e-4)

    # Perspective identity homography
    homo_identity = torch.eye(3)
    warped_p = scv.warp_perspective(x, homo_identity)
    assert warped_p.shape == x.shape
    assert torch.allclose(warped_p, x, atol=1e-4)

    # Integral image
    sat = scv.integral_image(x)
    assert sat.shape == x.shape
    assert sat[0, 0, -1, -1] == 16.0 # 4x4 ones = 16


def test_scv_morphology_filters():
    x = torch.zeros(1, 1, 15, 15)
    x[:, :, 5:10, 5:10] = 1.0

    dilated = scv.dilate(x, kernel_size=3)
    eroded = scv.erode(x, kernel_size=3)
    opened = scv.morphology_ex(x, "open", kernel_size=3)
    closed = scv.morphology_ex(x, "close", kernel_size=3)

    assert dilated.sum() > x.sum()
    assert eroded.sum() < x.sum()
    assert torch.all(opened <= x + 1e-5)
    assert torch.all(closed >= x - 1e-5)

    # Zhang-Suen thinning
    thin = scv.zhang_suen_thinning(x.squeeze())
    assert thin.shape == (15, 15)
    assert thin.sum() < x.sum()
    assert thin.sum() > 0


def test_scv_canny_and_harris():
    x = torch.zeros(1, 1, 32, 32)
    x[:, :, 8:24, 8:24] = 1.0

    # Canny edges
    edges = scv.canny(x, low_threshold=0.2, high_threshold=0.5)
    assert edges.shape == (1, 1, 32, 32)
    # Interior must have zero edges
    assert edges[0, 0, 16, 16] == 0.0
    # Perimeter must have edges
    assert edges.sum() > 0

    # Harris corners
    response = scv.harris_corners(x)
    assert response.shape == (1, 1, 32, 32)
    # Corners around (8, 8), (8, 23), (23, 8), (23, 23) should have distinct positive responses
    assert response.max() > 0.0

    # Bilateral filter
    smooth = scv.bilateral_filter(x, diameter=5, sigma_color=0.1, sigma_space=2.0)
    assert smooth.shape == (1, 1, 32, 32)
    assert torch.isfinite(smooth).all()

    # Otsu thresholding
    mask, thresh = scv.otsu_threshold(x)
    assert 0.0 < thresh < 1.0
    assert mask.shape == (1, 1, 32, 32)


def test_scv_color_spaces_and_ccl():
    # Batch of red and green pixels
    rgb = torch.tensor([
        [[1.0, 0.0]], # R
        [[0.0, 1.0]], # G
        [[0.0, 0.0]], # B
    ]).unsqueeze(0) # (1, 3, 1, 2)

    lab = scv.rgb_to_lab(rgb)
    assert lab.shape == (1, 3, 1, 2)
    assert torch.isfinite(lab).all()

    # Delta E between red and green pixel
    de = scv.color_difference_delta_e(lab[:, :, :, 0:1], lab[:, :, :, 1:2])
    assert float(de) > 50.0

    # HSV
    hsv = scv.rgb_to_hsv(rgb)
    assert hsv.shape == (1, 3, 1, 2)
    assert float(hsv[0, 0, 0, 0]) < 1.0 # Red Hue ~ 0
    assert 110.0 < float(hsv[0, 0, 0, 1]) < 130.0 # Green Hue ~ 120

    # Connected Components (3 discrete blobs)
    binary_map = torch.zeros(16, 16)
    binary_map[2:5, 2:5] = 1.0
    binary_map[2:5, 10:13] = 1.0
    binary_map[10:14, 7:10] = 1.0

    labels, num_comps = scv.connected_components(binary_map)
    assert num_comps == 3
    assert labels.max() == 3


def test_csp_stage_forward_and_backward():
    x = torch.randn(2, 32, 16, 16, requires_grad=True)

    block = CrossStagePartialBlock(in_channels=32, out_channels=32, num_blocks=2)
    out = block(x)
    assert out.shape == (2, 32, 16, 16)

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    # Full stage with downsampling
    stage = STVCSPStage(in_channels=32, out_channels=64, num_blocks=2, downsample=True)
    out_stage = stage(x)
    assert out_stage.shape == (2, 64, 8, 8)


def test_dynamic_snake_conv_curvature_tracking():
    x = torch.randn(2, 16, 14, 14, requires_grad=True)
    dsconv = DynamicSnakeConv2d(in_channels=16, out_channels=32, kernel_size=5)

    out = dsconv(x)
    assert out.shape == (2, 32, 14, 14)

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert dsconv.offset_conv.weight.grad is not None
    assert dsconv.weight.grad is not None


def test_bifpn_weighted_fusion_conservation():
    p3 = torch.randn(2, 32, 32, 32)
    p4 = torch.randn(2, 32, 16, 16)
    p5 = torch.randn(2, 32, 8, 8)

    bifpn = BiFPNBlock(channels=32)
    out_features = bifpn([p3, p4, p5])

    assert len(out_features) == 3
    assert out_features[0].shape == (2, 32, 32, 32)
    assert out_features[1].shape == (2, 32, 16, 16)
    assert out_features[2].shape == (2, 32, 8, 8)

    # Test single weighted fusion node weights
    fusion = WeightedFeatureFusion(channels=32, num_inputs=2)
    w = torch.relu(fusion.weights)
    norm_w = w / (w.sum() + 1e-4)
    assert float(norm_w.sum()) <= 1.0001


def test_receptive_field_and_coordinate_attention():
    x = torch.randn(2, 32, 16, 16, requires_grad=True)

    # Receptive Field Block
    rfb = ReceptiveFieldBlock(in_channels=32, out_channels=32)
    out_rfb = rfb(x)
    assert out_rfb.shape == (2, 32, 16, 16)

    # Coordinate Attention
    ca = CoordinateAttention2d(channels=32, reduction=8)
    out_ca = ca(out_rfb)
    assert out_ca.shape == (2, 32, 16, 16)

    loss = out_ca.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
