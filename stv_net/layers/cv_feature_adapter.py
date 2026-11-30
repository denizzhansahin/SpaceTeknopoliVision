"""CV Feature Adapter Layer for STV-Net.

Gated fusion module combining classical computer vision representations
(e.g., edge maps, distance transforms, texture response) with deep learned feature maps:
  G = sigmoid(W_g * [F || C] + b_g)
  F_fused = F + alpha * (G (*) (W_c * C))

Matches Roadmap Section 11.2 & Section 13.6:
- Zero-initialized alpha parameter guarantees exact baseline identity preservation at initialization
- Spatial dimension alignment via bilinear interpolation
- Autograd compatible end-to-end differentiable backprop
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class CVFeatureAdapter(nn.Module):
    """Gated fusion adapter for classical CV maps and deep neuro-transformer features."""

    def __init__(
        self,
        deep_channels: int,
        cv_channels: int = 1,
        init_alpha: float = 0.0,
    ):
        super().__init__()
        self.deep_channels = deep_channels
        self.cv_channels = cv_channels

        # 1x1 projection for CV maps
        self.cv_proj = nn.Conv2d(cv_channels, deep_channels, kernel_size=1, bias=False)

        # Gated fusion conv on concatenated [F || C]
        self.gate_conv = nn.Sequential(
            nn.Conv2d(deep_channels + cv_channels, deep_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # Learnable residual scale initialized to init_alpha (0.0 guarantees exact baseline identity)
        self.alpha = nn.Parameter(torch.full((1,), float(init_alpha), dtype=torch.float32))

    def forward(
        self,
        deep_features: torch.Tensor,
        cv_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse deep features with classic CV map.

        Args:
            deep_features: [B, C_deep, H, W]
            cv_map: [B, C_cv, H_cv, W_cv] or None
        """
        if cv_map is None:
            return deep_features

        # Align spatial dimensions if necessary
        b, c_f, h, w = deep_features.shape
        if cv_map.shape[-2:] != (h, w):
            cv_aligned = F.interpolate(cv_map, size=(h, w), mode="bilinear", align_corners=False)
        else:
            cv_aligned = cv_map

        # CV channel projection
        c_projected = self.cv_proj(cv_aligned)

        # Compute gate: G = sigmoid(W_g * [F || C])
        cat_features = torch.cat([deep_features, cv_aligned], dim=1)
        gate = self.gate_conv(cat_features)

        # Gated residual fusion
        fused = deep_features + self.alpha * (gate * c_projected)
        return fused
