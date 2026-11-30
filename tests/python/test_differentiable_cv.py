"""Tests for Differentiable Computer Vision Operators & Autograd Gradchecks (Phase Y4)."""

import pytest
import torch

from spaceteknopolivision.cv.diff import (
    diff_bilinear_resize,
    diff_color_jitter,
    diff_gamma,
    diff_gaussian_blur2d,
    diff_grid_sample,
    diff_rgb_to_grayscale,
    diff_soft_dilate,
    diff_soft_erode,
    diff_soft_gradient,
    diff_spatial_soft_argmax2d,
)
from spaceteknopolivision.vision.gradient_policy import (
    GradientPolicy,
    NonDifferentiableOperatorError,
    assert_differentiable,
)
from spaceteknopolivision.vision.operator_registry import OperatorRegistry


class TestDifferentiableCVGradchecks:
    """Rigorous analytical autograd gradient validation using torch.autograd.gradcheck."""

    def test_gradcheck_bilinear_resize(self):
        # Small float64 tensor for numerical gradcheck
        x = torch.randn(1, 2, 6, 6, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp: diff_bilinear_resize(inp, size=(4, 4), align_corners=True),
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_gradcheck_gamma(self):
        # Strictly positive float64 input
        x = torch.rand(1, 2, 4, 4, dtype=torch.float64, requires_grad=True) + 0.1
        assert torch.autograd.gradcheck(
            lambda inp: diff_gamma(inp, gamma=1.8),
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_gradcheck_color_jitter(self):
        x = torch.randn(1, 2, 4, 4, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp: diff_color_jitter(inp, brightness=0.2, contrast=1.2),
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_gradcheck_gaussian_blur2d(self):
        x = torch.randn(1, 1, 6, 6, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp: diff_gaussian_blur2d(inp, kernel_size=3, sigma=1.0),
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_gradcheck_soft_morphology(self):
        # Float64 smooth soft dilation with high temperature for numerical gradcheck
        x = torch.randn(1, 1, 4, 4, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp: diff_soft_dilate(inp, kernel_size=3, tau=1.0),
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_gradcheck_spatial_soft_argmax2d(self):
        # 2D heatmap [B, C, H, W]
        h = torch.randn(1, 2, 5, 5, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp: diff_spatial_soft_argmax2d(inp, beta=2.0),
            (h,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


class TestDifferentiableCVForward:
    """Forward execution and shape preservation tests with standard float32 tensors."""

    def test_rgb_to_grayscale(self):
        img = torch.rand(2, 3, 32, 32, dtype=torch.float32, requires_grad=True)
        gray = diff_rgb_to_grayscale(img)
        assert gray.shape == (2, 1, 32, 32)
        gray.sum().backward()
        assert img.grad is not None
        assert not torch.isnan(img.grad).any()

    def test_soft_gradient_computation(self):
        img = torch.rand(1, 1, 16, 16, dtype=torch.float32, requires_grad=True)
        grad_morph = diff_soft_gradient(img, kernel_size=3, tau=0.1)
        assert grad_morph.shape == (1, 1, 16, 16)
        # Dilate >= Erode, so morphological gradient should be >= 0 everywhere
        assert (grad_morph >= -1e-5).all()


class TestRule8DifferentiabilityGuard:
    """Tests Plan 18 Rule 8: Non-differentiable operators must not silently participate in autograd."""

    def test_assert_differentiable_raises_on_non_diff_tensor(self):
        x = torch.randn(4, 4, requires_grad=True)
        # Should raise NonDifferentiableOperatorError under autograd context
        with pytest.raises(NonDifferentiableOperatorError, match="Rule 8 Violation"):
            assert_differentiable("stv.cv.canny_scharr_edge.v1", x, policy=GradientPolicy.NONE)

    def test_assert_differentiable_allows_detached_tensor(self):
        x = torch.randn(4, 4, requires_grad=False)
        # Detached tensor should pass cleanly even with GradientPolicy.NONE
        assert_differentiable("stv.cv.canny_scharr_edge.v1", x, policy=GradientPolicy.NONE)

    def test_assert_differentiable_allows_grad_disabled_context(self):
        x = torch.randn(4, 4, requires_grad=True)
        # Under torch.no_grad(), no gradient can propagate so it should pass
        with torch.no_grad():
            assert_differentiable("stv.cv.canny_scharr_edge.v1", x, policy=GradientPolicy.NONE)

    def test_operator_registry_execute_guarded_blocks_autograd(self):
        registry = OperatorRegistry.instance()
        x = torch.randn(10, 10, requires_grad=True)
        # Canny edge is registered with differentiability='none'
        with pytest.raises(NonDifferentiableOperatorError):
            registry.execute_guarded("stv.cv.canny_scharr_edge.v1", x)
