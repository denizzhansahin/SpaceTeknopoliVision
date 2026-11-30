# tests/python/test_mobile_levelset_poincare.py
"""
Quality Gate Unit Tests for SpaceTeknopoliVision Planlama 16:
Universal Mobile SoC GPU Acceleration, Geodesic Active Contours (Level-Set PDE Refiner),
and Hyperbolic Poincaré Manifold Classification Head.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from stv_net.heads.hyperbolic_head import STVHyperbolicHead
from stv_net.heads.level_set_refiner import STVLevelSetRefiner, ContinuousSDFLoss


def test_hyperbolic_head_forward_and_shapes():
    """
    Quality Gate: Verify STVHyperbolicHead projects features into the Poincare ball
    and computes negative hyperbolic geodesic distances as class logits.
    """
    B, N, C, K, D = 2, 6, 64, 5, 16
    head = STVHyperbolicHead(in_features=C, num_classes=K, embedding_dim=D, curvature=1.0)

    x = torch.randn(B, N, C)
    out = head(x)

    assert out["embeddings"].shape == (B, N, D)
    assert out["logits"].shape == (B, N, K)
    assert out["distances"].shape == (B, N, K)

    # Logits are exactly negative geodesic distances to prototypes
    assert torch.allclose(out["logits"], -out["distances"], atol=1e-5)

    # All embeddings must strictly satisfy ||u|| < 1 / sqrt(c)
    norms = torch.linalg.norm(out["embeddings"], dim=-1)
    assert (norms < 1.0).all()


def test_hyperbolic_geodesic_isometry():
    """
    Quality Gate: Verify Riemannian metric properties:
    1. Identity: d_B(u, u) == 0
    2. Symmetry: d_B(u, v) == d_B(v, u)
    3. Positivity: d_B(u, v) > 0 for u != v
    """
    head = STVHyperbolicHead(in_features=16, num_classes=3, embedding_dim=8, curvature=1.0)

    u = torch.tensor([[0.2, -0.3, 0.1, 0.0, 0.4, -0.1, 0.2, -0.2]])
    v = torch.tensor([[-0.1, 0.3, -0.2, 0.1, -0.2, 0.3, 0.0, 0.1]])

    # Distance to self
    d_uu = head._poincare_distance(u, u)
    assert torch.abs(d_uu).item() < 1e-4

    # Symmetry
    d_uv = head._poincare_distance(u, v)
    d_vu = head._poincare_distance(v, u)
    assert d_uv.item() > 0.0
    assert torch.allclose(d_uv, d_vu, atol=1e-5)


def test_hyperbolic_head_autograd_stability():
    """
    Quality Gate: Verify backpropagation through hyperbolic distance and
    exponential mapping produces finite, non-NaN gradients.
    """
    head = STVHyperbolicHead(in_features=16, num_classes=4, embedding_dim=8, curvature=1.0)
    x = torch.randn(4, 16, requires_grad=True)
    target = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    out = head(x)
    loss = F.cross_entropy(out["logits"], target)

    assert not torch.isnan(loss)
    assert loss.item() > 0.0

    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()
    assert head.proj.weight.grad is not None
    assert not torch.isnan(head.proj.weight.grad).any()


def test_level_set_refiner_forward_and_bounds():
    """
    Quality Gate: Verify STVLevelSetRefiner evolves Signed Distance Functions
    and produces bounded probabilities [0, 1] aligned with image edges.
    """
    refiner = STVLevelSetRefiner(iterations=10, dt=0.1, balloon=0.2)

    image = torch.rand(2, 3, 32, 32)
    coarse_logits = torch.randn(2, 1, 32, 32)

    refined = refiner(coarse_logits, image)

    assert refined.shape == (2, 1, 32, 32)
    assert not torch.isnan(refined).any()
    assert (refined >= 0.0).all()
    assert (refined <= 1.0).all()


def test_continuous_sdf_loss_autograd():
    """
    Quality Gate: Verify ContinuousSDFLoss boundary alignment autograd pass.
    """
    loss_fn = ContinuousSDFLoss(boundary_weight=1.0)

    pred_mask = torch.rand(2, 1, 32, 32, requires_grad=True)
    target_mask = (torch.rand(2, 1, 32, 32) > 0.5).float()

    loss = loss_fn(pred_mask, target_mask)

    assert not torch.isnan(loss)
    assert loss.item() > 0.0

    loss.backward()
    assert pred_mask.grad is not None
    assert not torch.isnan(pred_mask.grad).any()
