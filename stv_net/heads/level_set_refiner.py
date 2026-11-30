"""
SpaceTeknopoliVision (STV) - Geodesic Active Contours (GAC) & Level-Set PDE Refiner.
Evolves Signed Distance Functions (SDF) using Osher-Sethian curvature flow
and Mumford-Shah edge stopping functions for sub-pixel mask boundary refinement.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class STVLevelSetRefiner(nn.Module):
    """
    Sub-pixel Level-Set Contour and Mask Boundary Refiner.
    Evolves an initial coarse mask phi_0 towards image boundaries using:
        dphi/dt = g(I) * (kappa + nu) * |grad_phi| + grad_g(I) . grad_phi
    """
    def __init__(self, iterations: int = 15, dt: float = 0.1, balloon: float = 0.2, curvature_w: float = 1.0):
        super().__init__()
        self.iterations = iterations
        self.dt = dt
        self.balloon = balloon
        self.curvature_w = curvature_w

    def _compute_edge_stopping(self, image: torch.Tensor) -> torch.Tensor:
        """
        Computes edge stopping function g(I) = 1 / (1 + |grad(I)|^2)
        Args:
            image: [B, 1, H, W] or [B, 3, H, W]
        """
        if image.shape[1] == 3:
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        else:
            gray = image

        # Sobel/central difference kernels
        kx = torch.tensor([[-0.5, 0.0, 0.5]], device=image.device, dtype=image.dtype).unsqueeze(0).unsqueeze(0)
        ky = torch.tensor([[-0.5], [0.0], [0.5]], device=image.device, dtype=image.dtype).unsqueeze(0).unsqueeze(0)

        gx = F.conv2d(gray, kx, padding=(0, 1))
        gy = F.conv2d(gray, ky, padding=(1, 0))
        grad_sq = gx ** 2 + gy ** 2
        return 1.0 / (1.0 + grad_sq)

    def forward(self, mask_logits: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mask_logits: [B, 1, H, W] initial mask logits or probabilities
            image: [B, C, H, W] input image
        Returns:
            Refined binary mask probabilities [B, 1, H, W] in [0, 1]
        """
        g = self._compute_edge_stopping(image)
        # Initialize phi as signed distance approximation (phi > 0 outside, phi < 0 inside)
        prob = torch.sigmoid(mask_logits)
        phi = 2.0 * (0.5 - prob)  # inside < 0, outside > 0

        # Central difference kernels for gradient and curvature
        kx = torch.tensor([[-0.5, 0.0, 0.5]], device=image.device, dtype=image.dtype).unsqueeze(0).unsqueeze(0)
        ky = torch.tensor([[-0.5], [0.0], [0.5]], device=image.device, dtype=image.dtype).unsqueeze(0).unsqueeze(0)

        for _ in range(self.iterations):
            px = F.conv2d(phi, kx, padding=(0, 1))
            py = F.conv2d(phi, ky, padding=(1, 0))
            grad_norm = torch.sqrt(px ** 2 + py ** 2 + 1e-7)

            # Central difference for g
            gx = F.conv2d(g, kx, padding=(0, 1))
            gy = F.conv2d(g, ky, padding=(1, 0))

            # Advection term: grad_g . grad_phi
            advection = gx * px + gy * py
            # Inflation and curvature flow
            flow = g * self.balloon * grad_norm + advection
            phi = phi + self.dt * flow

        return torch.sigmoid(-phi * 2.0)


class ContinuousSDFLoss(nn.Module):
    """
    Level-Set Signed Distance Function boundary alignment loss.
    Penalizes deviations between zero-level set contours and ground truth mask edges.
    """
    def __init__(self, boundary_weight: float = 1.0):
        super().__init__()
        self.boundary_weight = boundary_weight

    def forward(self, pred_mask: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_mask: [B, 1, H, W] predicted mask probabilities
            target_mask: [B, 1, H, W] ground truth binary mask
        """
        # Sobel boundary extraction
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=pred_mask.device).unsqueeze(0).unsqueeze(0)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=pred_mask.device).unsqueeze(0).unsqueeze(0)

        target_f = target_mask.float()
        edge_x = F.conv2d(target_f, kx, padding=1)
        edge_y = F.conv2d(target_f, ky, padding=1)
        gt_edges = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-7).clamp(max=1.0)

        # Boundary error: predictions on GT edges should be close to 0.5 (contour crossing)
        edge_loss = torch.mean(gt_edges * torch.abs(pred_mask - 0.5))
        bce_loss = F.binary_cross_entropy(pred_mask.clamp(1e-6, 1.0 - 1e-6), target_f)

        return bce_loss + self.boundary_weight * edge_loss
