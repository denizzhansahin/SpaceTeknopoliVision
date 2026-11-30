"""Geometry Conditioning Layer for STV-Net.

Condition deep feature representations on normalized geometric shape priors:
  e_elongation = lambda_max / (lambda_min + eps)
  e_fill = A_mask / (A_hull + eps)
  e_compact = 4 * pi * A / (P^2 + eps)

Modulation via Feature-wise Linear Modulation (FiLM):
  F_cond = (1 + delta_gamma) (*) F + beta
Zero-initialized modulation ensures the baseline backbone output is strictly unperturbed.
"""

from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn


class GeometryConditioning(nn.Module):
    """FiLM-based geometry conditioning module for deep feature maps."""

    def __init__(
        self,
        channels: int,
        geometry_dim: int = 3,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.channels = channels
        self.geometry_dim = geometry_dim

        # MLP predicting FiLM parameters [gamma, beta]
        self.mlp = nn.Sequential(
            nn.Linear(geometry_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * channels),
        )

        # Zero-initialize the final projection layer to guarantee identity passthrough at initialization
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        geometry_descriptors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply geometric FiLM modulation to features.

        Args:
            features: [B, C, H, W]
            geometry_descriptors: [B, geometry_dim] normalized shape descriptors
        """
        if geometry_descriptors is None:
            return features

        b, c, h, w = features.shape

        # Predict modulation parameters
        film_params = self.mlp(geometry_descriptors)  # [B, 2*C]
        delta_gamma = film_params[:, :c].unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta = film_params[:, c:].unsqueeze(-1).unsqueeze(-1)         # [B, C, 1, 1]

        # FiLM transformation with identity baseline: (1 + delta_gamma) * F + beta
        modulated = (1.0 + torch.tanh(delta_gamma)) * features + beta
        return modulated


def extract_batch_shape_descriptors(
    masks: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute normalized shape descriptors [elongation, fill_ratio, compactness] for binary masks.

    Args:
        masks: [B, H, W] or [B, 1, H, W] binary masks
    Returns:
        descriptors: [B, 3] tensor
    """
    if masks.ndim == 4:
        m = masks.squeeze(1).float()
    else:
        m = masks.float()

    b, h, w = m.shape
    descriptors = torch.zeros((b, 3), dtype=torch.float32, device=masks.device)

    # 1. Area = sum of mask pixels
    area = m.sum(dim=(-2, -1))  # [B]

    # 2. Approximate perimeter using gradient magnitude
    dy = torch.abs(m[:, 1:, :] - m[:, :-1, :]).sum(dim=(-2, -1))
    dx = torch.abs(m[:, :, 1:] - m[:, :, :-1]).sum(dim=(-2, -1))
    perimeter = dy + dx  # [B]

    # 3. Compactness = 4 * pi * A / (P^2 + eps)
    compactness = torch.clamp((4.0 * math.pi * area) / torch.clamp(perimeter * perimeter, min=eps), 0.0, 1.0)

    # 4. Fill ratio approximation against bounding box area
    # (Since convex hull on GPU is expensive, bounding box area provides a fast convex approximation)
    y_coords = torch.arange(h, device=masks.device).float().unsqueeze(0).unsqueeze(-1)
    x_coords = torch.arange(w, device=masks.device).float().unsqueeze(0).unsqueeze(0)

    for i in range(b):
        cur_m = m[i]
        if area[i] < 1.0:
            descriptors[i] = torch.tensor([1.0, 1.0, 1.0], device=masks.device)
            continue

        y_indices = torch.where(cur_m.sum(dim=-1) > 0)[0]
        x_indices = torch.where(cur_m.sum(dim=-2) > 0)[0]

        if len(y_indices) > 0 and len(x_indices) > 0:
            box_h = float(y_indices[-1] - y_indices[0] + 1)
            box_w = float(x_indices[-1] - x_indices[0] + 1)
            box_area = max(box_h * box_w, eps)
            fill_ratio = float(min(1.0, float(area[i]) / box_area))
            elongation = float(max(box_h, box_w) / max(min(box_h, box_w), 1.0))
        else:
            fill_ratio = 1.0
            elongation = 1.0

        descriptors[i, 0] = elongation
        descriptors[i, 1] = fill_ratio
        descriptors[i, 2] = compactness[i]

    return descriptors
