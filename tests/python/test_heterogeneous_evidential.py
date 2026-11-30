# tests/python/test_heterogeneous_evidential.py
"""
Quality Gate Unit Tests for SpaceTeknopoliVision Planlama 15:
Heterogeneous Hardware Acceleration (AMD ROCm, Intel SYCL, Apple Metal, CPU SIMD)
and Evidential Deep Learning (Dirichlet Epistemic Uncertainty & OOD Detection).
"""

import pytest
import torch
import torch.nn as nn

from stv_net.modules.heterogeneous_accelerator import HeterogeneousAccelerator
from stv_net.heads.evidential_head import STVEvidentialHead, STVEvidentialLoss


def test_heterogeneous_accelerator_detection():
    """
    Quality Gate: Verify unified device detection, capability querying,
    and asynchronous batch workload partitioning.
    """
    accel = HeterogeneousAccelerator(requested_backend="auto", igpu_split_ratio=0.75)
    info = accel.get_device_info()

    assert "device" in info
    assert "backend" in info
    assert isinstance(info["has_unified_memory"], bool)
    assert info["igpu_split_ratio"] == 0.75

    # Test batch workload dispatching
    batch = torch.randn(8, 3, 32, 32)
    dev_part, cpu_part = accel.dispatch_batch(batch)

    assert dev_part.shape[0] == 6  # 75% of 8
    assert dev_part.device.type == accel.active_device.type
    assert cpu_part is not None
    assert cpu_part.shape[0] == 2
    assert cpu_part.device.type == "cpu"


def test_evidential_head_forward_and_shapes():
    """
    Quality Gate: Verify STVEvidentialHead produces valid Dirichlet concentration parameters,
    expected probabilities, variance, and epistemic uncertainty.
    """
    B, N, C, K = 2, 8, 64, 5
    head = STVEvidentialHead(in_features=C, num_classes=K, ood_threshold=0.35)

    x = torch.randn(B, N, C)
    out = head(x)

    assert out["logits"].shape == (B, N, K)
    assert out["alpha"].shape == (B, N, K)
    assert out["prob"].shape == (B, N, K)
    assert out["uncertainty"].shape == (B, N)
    assert out["variance"].shape == (B, N, K)
    assert out["is_ood"].shape == (B, N)

    # Dirichlet concentrations must be >= 1.0 (evidence >= 0.0)
    assert (out["alpha"] >= 1.0).all()
    # Expected probabilities must sum to 1.0 along class dimension
    prob_sum = out["prob"].sum(dim=-1)
    assert torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5)
    # Epistemic uncertainty must lie in [0, 1]
    assert (out["uncertainty"] >= 0.0).all()
    assert (out["uncertainty"] <= 1.0).all()


def test_evidential_loss_autograd_stability():
    """
    Quality Gate: Verify Bayes risk loss + Dirichlet flat prior KL divergence
    generates numerically stable, non-NaN gradients across backward pass.
    """
    num_classes = 4
    head = STVEvidentialHead(in_features=16, num_classes=num_classes)
    loss_fn = STVEvidentialLoss(num_classes=num_classes, kl_weight=0.05)

    x = torch.randn(6, 16, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 1, 0], dtype=torch.long)

    out = head(x)
    loss = loss_fn(out["alpha"], targets)

    assert not torch.isnan(loss)
    assert not torch.isinf(loss)
    assert loss.item() > 0.0

    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()
    assert head.fc.weight.grad is not None
    assert not torch.isnan(head.fc.weight.grad).any()


def test_evidential_ood_synthetic_noise_rejection():
    """
    Quality Gate: Verify that zero-evidence / dark noise inputs trigger Out-of-Distribution
    rejection (u >= 0.35), while high-evidence familiar objects remain certain (u < 0.20).
    """
    K = 4
    head = STVEvidentialHead(in_features=16, num_classes=K, ood_threshold=0.35)

    # 1. Zero evidence input (low logits) -> u ≈ 1.0 -> OOD
    with torch.no_grad():
        head.fc.weight.zero_()
        head.fc.bias.fill_(-15.0)  # strong negative bias -> softplus(-15) ≈ 0 -> alpha ≈ 1

    x_noise = torch.randn(4, 16)
    out_noise = head(x_noise)

    # With alpha ≈ 1.0, S ≈ 4.0, u = K / S ≈ 4 / 4 = 1.0 -> Out of distribution
    assert (out_noise["uncertainty"] > 0.80).all()
    assert out_noise["is_ood"].all()

    # 2. Strong evidence input on class 0 -> u << 0.35 -> In-Distribution
    with torch.no_grad():
        head.fc.bias.data[0] = 50.0  # huge evidence on class 0

    x_signal = torch.zeros(4, 16)
    out_signal = head(x_signal)

    assert (out_signal["uncertainty"] < 0.20).all()
    assert not out_signal["is_ood"].any()


def test_subjective_logic_belief_conservation():
    """
    Quality Gate: Verify Dempster-Shafer Subjective Logic belief conservation law:
    sum_{k=1}^K b_k + u = 1.0 exactly.
    """
    K = 5
    head = STVEvidentialHead(in_features=32, num_classes=K)
    x = torch.randn(10, 32)
    out = head(x)

    alpha = out["alpha"]  # [10, K]
    evidence = alpha - 1.0
    S = alpha.sum(dim=-1, keepdim=True)

    belief = evidence / S  # [10, K]
    uncertainty = float(K) / S.squeeze(-1)  # [10]

    total_mass = belief.sum(dim=-1) + uncertainty
    assert torch.allclose(total_mass, torch.ones_like(total_mass), atol=1e-5)
