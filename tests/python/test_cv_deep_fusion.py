"""Unit and integration tests for CV/Deep feature fusion research (Faz X7)."""

import math
import torch
import numpy as np
import pytest

from stv_net.layers import (
    CVFeatureAdapter,
    GeometryConditioning,
    extract_batch_shape_descriptors,
    SoftMorphology,
    EdgeTextureAuxiliaryBranch,
)
from stv_net.training.fusion_experiment import (
    FusionExperimentConfig,
    FusionAblationEvaluator,
)


def test_cv_feature_adapter_zero_alpha_preserves_baseline():
    adapter = CVFeatureAdapter(deep_channels=16, cv_channels=1, init_alpha=0.0)

    deep_feats = torch.randn(2, 16, 32, 32)
    cv_map = torch.randn(2, 1, 32, 32)

    # When alpha=0.0, output must be identical to deep_feats
    fused = adapter(deep_feats, cv_map)
    assert torch.allclose(fused, deep_feats, atol=1e-6)

    # None cv_map returns deep_feats
    assert torch.equal(adapter(deep_feats, None), deep_feats)


def test_cv_feature_adapter_forward_and_backward():
    adapter = CVFeatureAdapter(deep_channels=8, cv_channels=2, init_alpha=0.5)

    deep_feats = torch.randn(2, 8, 20, 20, requires_grad=True)
    # Different resolution cv_map (should be interpolated to 20x20)
    cv_map = torch.randn(2, 2, 40, 40, requires_grad=True)

    fused = adapter(deep_feats, cv_map)
    assert fused.shape == (2, 8, 20, 20)

    # Compute loss and check gradients
    loss = fused.sum()
    loss.backward()

    assert deep_feats.grad is not None
    assert cv_map.grad is not None
    assert adapter.alpha.grad is not None


def test_geometry_conditioning_zero_init_identity():
    geom_cond = GeometryConditioning(channels=16, geometry_dim=3)

    features = torch.randn(2, 16, 24, 24)
    descriptors = torch.tensor([[1.0, 1.0, 1.0], [5.0, 0.5, 0.2]])

    # Because FiLM projection is zero-initialized, output is unperturbed
    modulated = geom_cond(features, descriptors)
    assert torch.allclose(modulated, features, atol=1e-6)

    # None descriptors returns features
    assert torch.equal(geom_cond(features, None), features)


def test_geometry_conditioning_film_modulation():
    geom_cond = GeometryConditioning(channels=8, geometry_dim=3)
    # Set non-zero weights in MLP
    nn_layer = geom_cond.mlp[-1]
    nn_layer.weight.data.normal_(0.0, 0.1)
    nn_layer.bias.data.normal_(0.0, 0.1)

    features = torch.randn(2, 8, 16, 16, requires_grad=True)
    descriptors = torch.tensor([[2.0, 0.8, 0.5], [1.5, 0.7, 0.6]], requires_grad=True)

    modulated = geom_cond(features, descriptors)
    assert modulated.shape == (2, 8, 16, 16)

    loss = modulated.sum()
    loss.backward()
    assert features.grad is not None
    assert descriptors.grad is not None


def test_extract_batch_shape_descriptors():
    # Mask 1: Circle at center (r=15, 64x64)
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    circle = ((x - 32) ** 2 + (y - 32) ** 2 <= 15 ** 2).float()

    # Mask 2: Highly elongated horizontal line (width=50, height=2)
    stripe = torch.zeros((64, 64), dtype=torch.float32)
    stripe[31:33, 7:57] = 1.0

    masks = torch.stack([circle, stripe], dim=0)
    desc = extract_batch_shape_descriptors(masks)

    assert desc.shape == (2, 3)

    # Circle: elongation close to 1, high compactness (rasterized grid discretization)
    assert desc[0, 0] < 1.5  # elongation
    assert desc[0, 2] > 0.5  # compactness
    assert desc[0, 2] > desc[1, 2]  # circle compactness much greater than stripe

    # Elongated stripe: elongation >> 1, low compactness
    assert desc[1, 0] > 10.0  # elongation 50/2 = 25
    assert desc[1, 2] < 0.2   # low compactness


def test_soft_morphology_dilation_and_erosion():
    morph = SoftMorphology(kernel_size=3, temperature=0.1, structuring_element="square")

    # Square patch at center: [1, 1, 16, 16]
    img = torch.zeros((1, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        img[0, 0, 6:10, 6:10] = 1.0

    # Dilate: area should expand
    dilated = morph(img, mode="dilate")
    assert dilated.shape == (1, 1, 16, 16)
    assert dilated.sum() > img.sum()

    # Erode: area should shrink
    eroded = morph(img, mode="erode")
    assert eroded.sum() < img.sum()

    # Gradient check: morphological gradient = dilate - erode
    grad = morph(img, mode="gradient")
    assert grad.shape == (1, 1, 16, 16)
    loss = grad.sum()
    loss.backward()
    assert img.grad is not None

    # Test cross structuring element
    morph_cross = SoftMorphology(kernel_size=3, temperature=0.1, structuring_element="cross")
    dil_cross = morph_cross(img, mode="dilate")
    assert dil_cross.shape == (1, 1, 16, 16)


def test_edge_texture_auxiliary_branch():
    aux = EdgeTextureAuxiliaryBranch(in_channels=16, mid_channels=8, enabled=True)

    features = torch.randn(2, 16, 32, 32)
    pred_edge = aux(features)
    assert pred_edge is not None
    assert pred_edge.shape == (2, 1, 32, 32)
    assert torch.all(pred_edge >= 0.0) and torch.all(pred_edge <= 1.0)

    # Compute auxiliary loss
    gt_edge = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
    gt_edge[:, :, 10:12, :] = 1.0
    loss = EdgeTextureAuxiliaryBranch.compute_auxiliary_loss(pred_edge, gt_edge)
    assert loss > 0.0
    assert torch.isfinite(loss)

    # Test disabled branch
    aux_disabled = EdgeTextureAuxiliaryBranch(in_channels=16, enabled=False)
    assert aux_disabled(features) is None


def test_fusion_ablation_evaluator_acceptance_gate():
    config = FusionExperimentConfig(
        primary_metric="map_50",
        min_metric_improvement=0.005,
        max_latency_overhead_ms=3.0,
        max_memory_overhead_mb=32.0,
    )
    evaluator = FusionAblationEvaluator(config)

    # Case 1: Successful improvement within budgets -> ACCEPTED
    res_pass = evaluator.evaluate(
        experiment_name="CVAdapter_P2",
        baseline_metrics={"map_50": 0.820, "recall_50": 0.780},
        fused_metrics={"map_50": 0.835, "recall_50": 0.795},  # +0.015 improvement
        baseline_latency_ms=12.0,
        fused_latency_ms=13.2,                                # +1.2 ms (< 3.0 ms)
        baseline_memory_mb=128.0,
        fused_memory_mb=136.0,                                # +8.0 MB (< 32 MB)
    )
    assert res_pass.passed_acceptance_gate is True
    assert res_pass.verdict == "ACCEPTED"
    assert math.isclose(res_pass.metric_delta, 0.015, abs_tol=1e-4)

    # Case 2: Insufficient improvement -> REJECTED_NO_IMPROVEMENT
    res_no_gain = evaluator.evaluate(
        experiment_name="FailedBranch",
        baseline_metrics={"map_50": 0.820},
        fused_metrics={"map_50": 0.821},  # only +0.001 (< 0.005)
        baseline_latency_ms=12.0,
        fused_latency_ms=12.5,
        baseline_memory_mb=128.0,
        fused_memory_mb=130.0,
    )
    assert res_no_gain.passed_acceptance_gate is False
    assert res_no_gain.verdict == "REJECTED_NO_IMPROVEMENT"

    # Case 3: Latency overhead violation -> REJECTED_LATENCY_VIOLATION
    res_slow = evaluator.evaluate(
        experiment_name="HeavyBranch",
        baseline_metrics={"map_50": 0.820},
        fused_metrics={"map_50": 0.840},  # +0.02 improvement
        baseline_latency_ms=12.0,
        fused_latency_ms=18.5,            # +6.5 ms (> 3.0 ms budget)
        baseline_memory_mb=128.0,
        fused_memory_mb=135.0,
    )
    assert res_slow.passed_acceptance_gate is False
    assert res_slow.verdict == "REJECTED_LATENCY_VIOLATION"
