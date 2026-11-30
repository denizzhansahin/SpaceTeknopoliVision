"""SpaceTeknopoliVision - Multi-Crop Visual Augmentation Sampler (Phase Y6).

Generates global and local view crops for scale-invariant self-supervised pretraining.
Conforms to Plan 18 Section 4.3.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiCropSampler(nn.Module):
    """Generates global and local visual crops from an input image batch."""

    def __init__(
        self,
        global_crop_size: Tuple[int, int] = (64, 64),
        local_crop_size: Tuple[int, int] = (32, 32),
        num_local_crops: int = 4,
        global_scale: Tuple[float, float] = (0.5, 1.0),
        local_scale: Tuple[float, float] = (0.1, 0.4),
    ):
        super().__init__()
        self.global_crop_size = global_crop_size
        self.local_crop_size = local_crop_size
        self.num_local_crops = num_local_crops
        self.global_scale = global_scale
        self.local_scale = local_scale

    def _random_crop_and_resize(
        self,
        images: torch.Tensor,
        target_size: Tuple[int, int],
        scale_range: Tuple[float, float],
    ) -> torch.Tensor:
        """Applies random scale crop and bilinear interpolation."""
        B, C, H, W = images.shape
        min_scale, max_scale = scale_range

        # Random scale per batch
        scale = torch.empty(B, device=images.device).uniform_(min_scale, max_scale)
        crop_h = torch.clamp((H * torch.sqrt(scale)).long(), 4, H)
        crop_w = torch.clamp((W * torch.sqrt(scale)).long(), 4, W)

        # Vectorized crop using affine grid
        theta = torch.zeros(B, 2, 3, device=images.device, dtype=images.dtype)
        theta[:, 0, 0] = crop_w.float() / float(W)
        theta[:, 1, 1] = crop_h.float() / float(H)

        # Random offsets in [-1, 1]
        max_tx = 1.0 - theta[:, 0, 0]
        max_ty = 1.0 - theta[:, 1, 1]
        theta[:, 0, 2] = torch.empty(B, device=images.device).uniform_(-1.0, 1.0) * torch.clamp(max_tx, 0.0, 1.0)
        theta[:, 1, 2] = torch.empty(B, device=images.device).uniform_(-1.0, 1.0) * torch.clamp(max_ty, 0.0, 1.0)

        grid = F.affine_grid(theta, [B, C, target_size[0], target_size[1]], align_corners=False)
        crops = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return crops

    def forward(self, images: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        """Samples 2 global views and num_local_crops local views."""
        # 2 Global crops
        g1 = self._random_crop_and_resize(images, self.global_crop_size, self.global_scale)
        g2 = self._random_crop_and_resize(images, self.global_crop_size, self.global_scale)

        # Local crops
        local_crops = []
        for _ in range(self.num_local_crops):
            loc = self._random_crop_and_resize(images, self.local_crop_size, self.local_scale)
            local_crops.append(loc)

        return {
            "global_crops": [g1, g2],
            "local_crops": local_crops,
        }
