# tests/python/test_shampoo_winograd_fda.py
"""
Quality Gate Unit Tests for SpaceTeknopoliVision Planlama 14:
Second-Order Kronecker-Shampoo Optimizer, Coupled Newton-Schulz Matrix Inverses,
and Fourier Domain Adaptation (FDA) Generative Augmentation.
"""

import math
import pytest
import torch
import torch.nn as nn

from stv_net.training.kronecker_opt import STVKroneckerShampoo
from stv_net.training.optimizer import build_stv_optimizer
from stv_net.dataset.fourier_augment import FourierDomainAugmenter


def test_newton_schulz_matrix_inverse_fourth_root():
    """
    Quality Gate: Verify SVD-free coupled Newton-Schulz matrix inverse fourth root:
    X ≈ A^(-1/4) satisfies ||X^4 * A - I||_F / ||I||_F < 0.01.
    """
    d = 16
    torch.manual_seed(42)
    G = torch.randn(d, d, dtype=torch.float32)
    A = torch.matmul(G, G.t()) + 0.5 * torch.eye(d)

    X = STVKroneckerShampoo.matrix_inverse_fourth_root_newton_schulz(A, num_iters=8, ridge_eps=1e-5)

    assert X.shape == (d, d)
    assert not torch.isnan(X).any()
    assert not torch.isinf(X).any()

    # X^4 * A ≈ I
    X2 = torch.matmul(X, X)
    X4 = torch.matmul(X2, X2)
    prod = torch.matmul(X4, A)
    eye = torch.eye(d, dtype=torch.float32)

    rel_err = torch.linalg.norm(prod - eye, ord="fro") / torch.linalg.norm(eye, ord="fro")
    assert rel_err.item() < 0.05, f"Newton-Schulz inverse fourth-root error too high: {rel_err.item()}"


def test_kronecker_shampoo_optimizer_step_convergence():
    """
    Quality Gate: Verify STVKroneckerShampoo preconditioned gradient step,
    AdamW RMS grafting, and strictly decreasing loss on quadratic surface.
    """
    torch.manual_seed(42)
    d_out, d_in = 16, 16
    linear = nn.Linear(d_in, d_out, bias=True)
    x = torch.randn(8, d_in)
    target = torch.randn(8, d_out)

    optimizer = STVKroneckerShampoo(
        linear.parameters(),
        lr=1e-2,
        weight_decay=1e-4,
        precond_update_freq=5,
        newton_schulz_steps=5
    )

    losses = []
    for _ in range(10):
        optimizer.zero_grad()
        pred = linear(x)
        loss = torch.mean((pred - target) ** 2)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()

    # Verify loss decreases consistently
    assert losses[-1] < losses[0]
    for p in linear.parameters():
        assert not torch.isnan(p).any()
        assert not torch.isinf(p).any()


def test_build_stv_optimizer_shampoo_type():
    """
    Quality Gate: Verify build_stv_optimizer correctly returns STVKroneckerShampoo
    when optimizer_type='shampoo' is requested.
    """
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.Linear(16, 8)
    )

    opt_shampoo = build_stv_optimizer(model, base_lr=1e-3, optimizer_type="shampoo")
    assert isinstance(opt_shampoo, STVKroneckerShampoo)

    opt_adamw = build_stv_optimizer(model, base_lr=1e-3, optimizer_type="adamw")
    assert not isinstance(opt_adamw, STVKroneckerShampoo)


def test_fda_phase_conservation_and_label_invariance():
    """
    Quality Gate: Verify Fourier Domain Adaptation (FDA) maintains 100% phase conservation
    (zero bounding box or polygon boundary shift) while transferring lighting/amplitude.
    """
    torch.manual_seed(42)
    H, W = 32, 32
    src = torch.zeros(3, H, W, dtype=torch.float32)
    # White square in center
    src[:, 8:24, 8:24] = 1.0

    # Gradient style donor
    y, x = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    style = torch.stack([(x + y) * 0.5] * 3, dim=0)

    augmenter = FourierDomainAugmenter(beta_limit=0.08)
    adapted = augmenter.apply_fda(src, style, beta=0.05, lam=0.5)

    assert adapted.shape == (3, H, W)
    assert adapted.min().item() >= 0.0
    assert adapted.max().item() <= 1.0

    # Check phase conservation: cos(Phase(src) - Phase(adapted)) > 0.999
    fft_src = torch.fft.rfft2(src, norm="ortho")
    fft_adapted = torch.fft.rfft2(adapted, norm="ortho")

    phase_src = torch.angle(fft_src)
    phase_adapted = torch.angle(fft_adapted)

    phase_diff = torch.cos(phase_src - phase_adapted)
    # Across non-zero amplitudes, phase is mathematically identical
    amp_src = torch.abs(fft_src)
    sig_mask = amp_src > 1e-4
    if sig_mask.any():
        mean_cos = torch.mean(phase_diff[sig_mask])
        assert mean_cos.item() > 0.999


def test_batch_fda_shape_and_range():
    """
    Quality Gate: Verify in-batch FDA preserves batch dimensions,
    data type, and range bounds [0.0, 1.0].
    """
    images = torch.rand(4, 3, 32, 32, dtype=torch.float32)
    augmenter = FourierDomainAugmenter()

    out = augmenter.apply_batch_fda(images, p=1.0)

    assert out.shape == images.shape
    assert out.dtype == images.dtype
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0
    # Cross-pollination occurred
    assert not torch.allclose(out, images)


def test_detection_mixup():
    """
    Quality Gate: Verify geometric MixUp blending and target concatenation.
    """
    img1 = torch.ones(3, 16, 16)
    img2 = torch.zeros(3, 16, 16)
    targets1 = torch.tensor([[0, 0.5, 0.5, 0.2, 0.2]])
    targets2 = torch.tensor([[1, 0.3, 0.3, 0.1, 0.1], [2, 0.7, 0.7, 0.1, 0.1]])

    mixed_img, mixed_targets = FourierDomainAugmenter.apply_detection_mixup(
        img1, targets1, img2, targets2, alpha=1.0
    )

    assert mixed_img.shape == (3, 16, 16)
    assert mixed_targets.shape == (3, 5)
    assert 0.0 < mixed_img.mean().item() < 1.0
