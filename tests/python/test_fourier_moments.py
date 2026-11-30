# tests/python/test_fourier_moments.py
"""
Quality Gate Unit Tests for SpaceTeknopoliVision Planlama 13:
Differential Polygon Topology, Green's Theorem Moments, 7 Hu Invariants,
and Differentiable Elliptic Fourier Descriptor (EFD) Head.
"""

import math
import numpy as np
import pytest
import torch

from stv_net.heads.fourier_contour import (
    STVFourierContourHead,
    GreenHuMomentCalculator,
)


def test_green_moment_calculator_shapes():
    """
    Quality Gate: Verify exact analytical area, centroid, and inertia tensor
    extraction on an axis-aligned rectangle via Green's Theorem.
    """
    # Rectangle of width 40, height 20 centered at (50, 60)
    rect = torch.tensor([
        [30.0, 50.0],
        [70.0, 50.0],
        [70.0, 70.0],
        [30.0, 70.0]
    ], dtype=torch.float32)

    res = GreenHuMomentCalculator.compute_invariants(rect)

    assert abs(res["area"].item() - 800.0) < 0.05
    assert abs(res["centroid"][0].item() - 50.0) < 0.05
    assert abs(res["centroid"][1].item() - 60.0) < 0.05
    assert abs(res["perimeter"].item() - 120.0) < 0.05
    assert abs(res["orientation_rad"].item()) < 0.05

    # Eccentricity: sqrt(1 - 1/4) = sqrt(0.75) ≈ 0.8660
    assert abs(res["eccentricity"].item() - 0.8660) < 0.02


def test_hu_moments_sim2_invariance():
    """
    Quality Gate: Verify SIM(2) rotation, scaling, and translation invariance
    of Ming-Kuei Hu invariants phi_1 .. phi_6.
    """
    # Asymmetric polygon with distinct moments
    p1 = torch.tensor([
        [0.0, 0.0],
        [30.0, 0.0],
        [30.0, 10.0],
        [10.0, 10.0],
        [10.0, 40.0],
        [0.0, 40.0]
    ], dtype=torch.float32)

    # Transform: Scale 2.5x, Rotate 37.2 degrees, Translate (+150, -80)
    scale = 2.5
    theta = 37.2 * math.pi / 180.0
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rot_mat = torch.tensor([[cos_t, -sin_t], [sin_t, cos_t]], dtype=torch.float32)

    p2 = (p1 * scale) @ rot_mat.t() + torch.tensor([150.0, -80.0])

    res1 = GreenHuMomentCalculator.compute_invariants(p1)
    res2 = GreenHuMomentCalculator.compute_invariants(p2)

    hu1 = res1["hu_moments"]
    hu2 = res2["hu_moments"]

    # phi_1 through phi_6 must be invariant under SIM(2)
    for k in range(6):
        val1 = hu1[k].item()
        val2 = hu2[k].item()
        rel_diff = abs(val1 - val2) / (abs(val1) + 1e-12)
        assert rel_diff < 0.02, f"Hu invariant phi_{k+1} violated invariance: {val1} vs {val2}"


def test_hu7_reflection_chirality():
    """
    Quality Gate: Verify skew invariant phi_7 detects chirality by reversing sign
    under spatial reflection while phi_1 .. phi_6 remain identical.
    """
    p1 = torch.tensor([
        [0.0, 0.0],
        [25.0, 0.0],
        [25.0, 15.0],
        [10.0, 10.0],
        [5.0, 35.0],
        [0.0, 30.0]
    ], dtype=torch.float32)

    p_reflect = p1.clone()
    p_reflect[:, 0] = -p_reflect[:, 0]  # Reflect across Y-axis

    res1 = GreenHuMomentCalculator.compute_invariants(p1)
    res_ref = GreenHuMomentCalculator.compute_invariants(p_reflect)

    hu1 = res1["hu_moments"]
    hu_ref = res_ref["hu_moments"]

    # phi_1 .. phi_6 identical
    for k in range(6):
        rel_diff = abs(hu1[k].item() - hu_ref[k].item()) / (abs(hu1[k].item()) + 1e-12)
        assert rel_diff < 0.01

    # phi_7 must be strictly non-zero and flip sign
    phi7_1 = hu1[6].item()
    phi7_ref = hu_ref[6].item()
    assert abs(phi7_1) > 1e-12
    rel_cancel = abs(phi7_1 + phi7_ref) / abs(phi7_1)
    assert rel_cancel < 0.02


def test_fourier_contour_head_forward_backward():
    """
    Quality Gate: Verify STVFourierContourHead autograd stability,
    differentiable GEMM reconstruction, and non-NaN gradient backward pass.
    """
    B, Q, d_model = 2, 4, 64
    head = STVFourierContourHead(d_model=d_model, num_harmonics=8, num_contour_points=32)

    queries = torch.randn(B, Q, d_model, requires_grad=True)
    ref_boxes = torch.tensor([
        [[0.5, 0.5, 0.2, 0.3], [0.3, 0.4, 0.1, 0.1], [0.7, 0.6, 0.4, 0.2], [0.2, 0.8, 0.15, 0.25]],
        [[0.4, 0.5, 0.3, 0.3], [0.6, 0.3, 0.2, 0.1], [0.8, 0.8, 0.1, 0.2], [0.1, 0.2, 0.05, 0.05]]
    ], dtype=torch.float32)

    pred_polygons, harmonics = head(queries, ref_boxes)

    assert pred_polygons.shape == (B, Q, 32, 2)
    assert harmonics.shape == (B, Q, 8, 4)

    # Verify closed contour continuity
    loss = pred_polygons.norm(p=2) + harmonics.norm(p=2)
    loss.backward()

    assert queries.grad is not None
    assert not torch.isnan(queries.grad).any()
    assert not torch.isinf(queries.grad).any()


def test_kuhl_giardina_efd_reconstruction_fidelity():
    """
    Quality Gate: Verify Kuhl & Giardina analytical closed-integral EFD encoding
    and inverse Fourier synthesis polygon fidelity.
    """
    # 24-point smooth ellipse
    V = 24
    angles = torch.linspace(0, 2 * math.pi, steps=V + 1)[:-1]
    a_rad, b_rad = 30.0, 15.0
    poly = torch.stack([50.0 + a_rad * torch.cos(angles), 50.0 + b_rad * torch.sin(angles)], dim=-1)  # [V, 2]

    centers, harmonics = STVFourierContourHead.encode_polygon_to_efd(poly.unsqueeze(0), num_harmonics=8)

    assert centers.shape == (1, 2)
    assert harmonics.shape == (1, 8, 4)
    assert abs(centers[0, 0].item() - 50.0) < 1.0
    assert abs(centers[0, 1].item() - 50.0) < 1.0

    # Reconstruct 48 points
    head = STVFourierContourHead(d_model=64, num_harmonics=8, num_contour_points=48)
    cos_T = head.basis_cos.t()
    sin_T = head.basis_sin.t()

    recon_x = centers[:, 0:1] + torch.matmul(harmonics[..., 0], cos_T) + torch.matmul(harmonics[..., 1], sin_T)
    recon_y = centers[:, 1:2] + torch.matmul(harmonics[..., 2], cos_T) + torch.matmul(harmonics[..., 3], sin_T)
    recon_poly = torch.stack([recon_x, recon_y], dim=-1).squeeze(0)  # [48, 2]

    # Verify area of reconstructed polygon matches theoretical pi * a * b ≈ 1413.7
    recon_desc = GreenHuMomentCalculator.compute_invariants(recon_poly)
    assert abs(recon_desc["area"].item() - 1413.7) < 80.0


def test_spectral_contour_loss():
    """
    Quality Gate: Verify Sobolev H^1 frequency loss and spatial L1 loss computation.
    """
    head = STVFourierContourHead(d_model=64, num_harmonics=8, num_contour_points=32)

    pred_poly = torch.randn(4, 32, 2, requires_grad=True)
    pred_harm = torch.randn(4, 8, 4, requires_grad=True)

    V = 16
    angles = torch.linspace(0, 2 * math.pi, steps=V + 1)[:-1]
    gt_poly = torch.stack([
        torch.stack([20.0 * torch.cos(angles), 20.0 * torch.sin(angles)], dim=-1)
        for _ in range(4)
    ], dim=0)  # [4, V, 2]

    loss = head.compute_spectral_contour_loss(pred_poly, pred_harm, gt_poly)

    assert loss.dim() == 0
    assert loss.item() > 0.0

    loss.backward()
    assert pred_poly.grad is not None
    assert pred_harm.grad is not None
    assert not torch.isnan(pred_poly.grad).any()
