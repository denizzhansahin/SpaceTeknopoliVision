"""Edge and Texture Auxiliary Branch for STV-Net.

Provides auxiliary supervision signals during training:
- Predicts boundary/edge saliency maps from intermediate backbone representations
- Zero inference overhead when detached or disabled via configuration
- Auxiliary binary loss against edge ground truth
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeTextureAuxiliaryBranch(nn.Module):
    """Lightweight auxiliary convolutional head for edge/texture supervision."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: Optional[int] = None,
        enabled: bool = True,
    ):
        super().__init__()
        self.enabled = enabled
        mid = mid_channels or max(16, in_channels // 2)

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> Optional[torch.Tensor]:
        """Forward pass predicting [B, 1, H, W] edge map in [0, 1]."""
        if not self.enabled:
            return None
        return self.head(features)

    @staticmethod
    def compute_auxiliary_loss(
        pred_edge: torch.Tensor,
        gt_edge: torch.Tensor,
        weight_positive: float = 2.0,
    ) -> torch.Tensor:
        """Weighted binary cross entropy loss emphasizing edge contours."""
        # Align target resolution if needed
        if pred_edge.shape[-2:] != gt_edge.shape[-2:]:
            gt_aligned = F.interpolate(gt_edge, size=pred_edge.shape[-2:], mode="nearest")
        else:
            gt_aligned = gt_edge

        # Positive class weighting for edge pixels
        pos_weight = torch.tensor([weight_positive], device=pred_edge.device)
        # Logit-equivalent formulation for numerical stability
        pred_clamped = torch.clamp(pred_edge, 1e-7, 1.0 - 1e-7)
        logits = torch.log(pred_clamped / (1.0 - pred_clamped))

        loss = F.binary_cross_entropy_with_logits(
            logits, gt_aligned, pos_weight=pos_weight
        )
        return loss
