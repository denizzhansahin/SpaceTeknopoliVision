"""Differentiable Soft Morphology Module for STV-Net.

Implements differentiable morphological erosion and dilation via smoothed log-sum-exp
approximations with temperature tau:
  SoftDilation(I) = tau * log sum exp(I / tau)
  SoftErosion(I)  = -tau * log sum exp(-I / tau)

Matches Roadmap Section 13.2:
- Allows gradient propagation back through morphological shape and boundary priors
- Supports flat structuring elements (square, cross, disk)
- Stable numerical formulation preventing exponent overflow
"""

from __future__ import annotations

import math
from typing import Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftMorphology(nn.Module):
    """Differentiable soft morphological operator with temperature parameter tau."""

    def __init__(
        self,
        kernel_size: int = 3,
        temperature: float = 0.1,
        structuring_element: Literal["square", "cross", "disk"] = "square",
    ):
        super().__init__()
        assert kernel_size % 2 == 1, f"kernel_size must be odd, got {kernel_size}"
        self.kernel_size = kernel_size
        self.temperature = max(1e-4, float(temperature))
        self.structuring_element = structuring_element

        # Construct structuring element mask [1, 1, K, K]
        mask = self._create_structuring_element(kernel_size, structuring_element)
        self.register_buffer("struct_mask", mask)

    @staticmethod
    def _create_structuring_element(k: int, shape: str) -> torch.Tensor:
        center = k // 2
        mask = torch.ones((k, k), dtype=torch.float32)

        if shape == "cross":
            mask = torch.zeros((k, k), dtype=torch.float32)
            mask[center, :] = 1.0
            mask[:, center] = 1.0
        elif shape == "disk":
            y, x = torch.meshgrid(torch.arange(k), torch.arange(k), indexing="ij")
            dist_sq = (x - center) ** 2 + (y - center) ** 2
            mask = (dist_sq <= center ** 2).float()

        return mask.view(1, 1, k, k)

    def soft_dilate(
        self,
        x: torch.Tensor,
        tau: Optional[float] = None,
    ) -> torch.Tensor:
        """Differentiable soft dilation: max-approximation via tau * logsumexp(x / tau)."""
        temp = tau or self.temperature
        pad = self.kernel_size // 2

        # x: [B, C, H, W]
        b, c, h, w = x.shape
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")

        # Unfold into sliding patches [B, C * K * K, L]
        patches = F.unfold(x_pad, kernel_size=self.kernel_size)
        # Reshape to [B, C, K*K, H, W]
        k_sq = self.kernel_size * self.kernel_size
        patches = patches.view(b, c, k_sq, h, w)

        # Apply structuring element mask
        mask_flat = self.struct_mask.view(1, 1, k_sq, 1, 1).to(dtype=x.dtype, device=x.device)
        # Mask out excluded elements with large negative value
        masked_patches = torch.where(mask_flat > 0, patches, torch.tensor(-1e6, device=x.device, dtype=x.dtype))


        # Numerically stable LogSumExp over neighborhood
        scaled = masked_patches / temp
        max_val, _ = torch.max(scaled, dim=2, keepdim=True)
        lse = max_val + torch.log(torch.sum(torch.exp(scaled - max_val), dim=2, keepdim=True) + 1e-9)

        dilated = (lse * temp).squeeze(2)
        return dilated

    def soft_erode(
        self,
        x: torch.Tensor,
        tau: Optional[float] = None,
    ) -> torch.Tensor:
        """Differentiable soft erosion: min-approximation via -tau * logsumexp(-x / tau)."""
        # Soft erosion is dual of dilation: erode(x) = -dilate(-x)
        return -self.soft_dilate(-x, tau=tau)

    def forward(
        self,
        x: torch.Tensor,
        mode: Literal["dilate", "erode", "gradient"] = "dilate",
    ) -> torch.Tensor:
        """Apply soft morphology operation.

        Modes:
          - 'dilate': soft dilation
          - 'erode': soft erosion
          - 'gradient': morphological gradient (dilate - erode)
        """
        if mode == "dilate":
            return self.soft_dilate(x)
        elif mode == "erode":
            return self.soft_erode(x)
        elif mode == "gradient":
            return self.soft_dilate(x) - self.soft_erode(x)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'dilate', 'erode', or 'gradient'.")
