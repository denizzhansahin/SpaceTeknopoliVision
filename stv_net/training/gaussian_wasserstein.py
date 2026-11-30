# stv_net/training/gaussian_wasserstein.py
"""
SpaceTeknopoliVision (STV) - Probabilistic Geometry & Riemannian Box Losses
Implements:
1. 2D Gaussian Wasserstein-2 Distance & Normalized Wasserstein Distance (NWD)
2. Scale-Invariant Kullback-Leibler Divergence (KLD / Jeffreys Divergence)
3. Symmetric Positive Definite (SPD Sym_2^+) Log-Euclidean Geodesic Loss
"""

import math
from typing import Tuple, Optional
import torch
import torch.nn as nn


class ProbabilisticBoxLoss(nn.Module):
    """
    Optimizes bounding boxes as 2D continuous Gaussian probability distributions
    N(mu, Sigma) and Sym_2^+ Riemannian manifold tensors rather than sharp Dirac rectangles.
    """

    def __init__(
        self,
        tau_scale: float = 0.05,
        nwd_weight: float = 0.5,
        kld_weight: float = 0.2,
        spd_weight: float = 0.3,
        eps: float = 1e-7
    ):
        super().__init__()
        self.tau_scale = tau_scale
        self.nwd_weight = nwd_weight
        self.kld_weight = kld_weight
        self.spd_weight = spd_weight
        self.eps = eps

    @staticmethod
    def box_to_2d_gaussian(
        boxes: torch.Tensor,
        angles_rad: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Converts [N, 4] bounding boxes in (xc, yc, w, h) into 2D Gaussian parameters.
        Returns:
            mu: [N, 2] center coordinates
            cov: [N, 2, 2] Symmetric Positive Definite covariance matrix (Sym_2^+)
        """
        xc, yc, w, h = boxes.unbind(dim=-1)
        mu = torch.stack([xc, yc], dim=-1)  # [N, 2]

        var_x = (w.clamp(min=1e-5) ** 2) * 0.25
        var_y = (h.clamp(min=1e-5) ** 2) * 0.25

        if angles_rad is None:
            zero = torch.zeros_like(var_x)
            row0 = torch.stack([var_x, zero], dim=-1)
            row1 = torch.stack([zero, var_y], dim=-1)
            cov = torch.stack([row0, row1], dim=-2)  # [N, 2, 2]
        else:
            cos_t = torch.cos(angles_rad)
            sin_t = torch.sin(angles_rad)
            cos2 = cos_t * cos_t
            sin2 = sin_t * sin_t
            cs = cos_t * sin_t

            a = var_x * cos2 + var_y * sin2
            b = (var_x - var_y) * cs
            c = var_x * sin2 + var_y * cos2

            row0 = torch.stack([a, b], dim=-1)
            row1 = torch.stack([b, c], dim=-1)
            cov = torch.stack([row0, row1], dim=-2)

        return mu, cov

    def compute_nwd_loss(
        self,
        pred_boxes: torch.Tensor,  # [N, 4] -> (xc, yc, w, h)
        gt_boxes: torch.Tensor     # [N, 4] -> (xc, yc, w, h)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes closed-form 2nd-order Wasserstein-2 distance and Normalized Wasserstein Distance (NWD).
        Guarantees smooth non-zero gradient even when IoU == 0 for small or disjoint objects.
        """
        px, py, pw, ph = pred_boxes.unbind(dim=-1)
        gx, gy, gw, gh = gt_boxes.unbind(dim=-1)

        center_dist_sq = (px - gx) ** 2 + (py - gy) ** 2
        wh_dist_sq = ((pw - gw) ** 2 + (ph - gh) ** 2) * 0.25
        w2_sq = center_dist_sq + wh_dist_sq

        w2_dist = torch.sqrt(w2_sq + self.eps) - math.sqrt(self.eps)
        nwd_score = torch.exp(-w2_dist / self.tau_scale)
        loss_nwd = 1.0 - nwd_score
        return loss_nwd, nwd_score.detach()

    def compute_scale_invariant_kld_loss(
        self,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor
    ) -> torch.Tensor:
        """
        Symmetric Kullback-Leibler (Jeffreys) Divergence:
        D_KL(N_p || N_g) + D_KL(N_g || N_p).
        Normalizes center displacement by target dimensions, ensuring scale invariance.
        """
        px, py, pw, ph = pred_boxes.unbind(dim=-1)
        gx, gy, gw, gh = gt_boxes.unbind(dim=-1)

        pw_c = pw.clamp(min=1e-4)
        ph_c = ph.clamp(min=1e-4)
        gw_c = gw.clamp(min=1e-4)
        gh_c = gh.clamp(min=1e-4)

        dx_sq = (px - gx) ** 2
        dy_sq = (py - gy) ** 2

        # Forward KLD: D_KL(N_p || N_g)
        var_ratio_w = (pw_c / gw_c) ** 2
        var_ratio_h = (ph_c / gh_c) ** 2
        maha_p_to_g = 4.0 * (dx_sq / (gw_c ** 2) + dy_sq / (gh_c ** 2))
        log_ratio = torch.log(var_ratio_w + self.eps) + torch.log(var_ratio_h + self.eps)
        kld_pg = 0.5 * (var_ratio_w + var_ratio_h + maha_p_to_g - log_ratio - 2.0)

        # Reverse KLD: D_KL(N_g || N_p)
        inv_ratio_w = (gw_c / pw_c) ** 2
        inv_ratio_h = (gh_c / ph_c) ** 2
        maha_g_to_p = 4.0 * (dx_sq / (pw_c ** 2) + dy_sq / (ph_c ** 2))
        kld_gp = 0.5 * (inv_ratio_w + inv_ratio_h + maha_g_to_p + log_ratio - 2.0)

        jeffreys_div = 0.5 * (kld_pg + kld_gp)
        return 1.0 - 1.0 / (1.0 + torch.log1p(jeffreys_div.clamp(min=0.0)))

    @staticmethod
    def sym2_matrix_log(cov: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Closed-form analytical matrix logarithm for 2x2 Sym_2^+ matrices without SVD:
        Projects the curved Riemannian manifold into Euclidean tangent space Sym_2.
        cov: [..., 2, 2] -> [[a, b], [b, c]]
        """
        a = cov[..., 0, 0]
        b = cov[..., 0, 1]
        c = cov[..., 1, 1]

        trace = a + c
        diff = a - c
        delta = torch.sqrt(diff * diff + 4.0 * b * b + eps)

        lam1 = (trace + delta) * 0.5
        lam2 = (trace - delta).clamp(min=eps) * 0.5

        log_l1 = torch.log(lam1.clamp(min=eps))
        log_l2 = torch.log(lam2.clamp(min=eps))

        theta = 0.5 * torch.atan2(2.0 * b, diff + eps)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        cos2 = cos_t * cos_t
        sin2 = sin_t * sin_t
        cs = cos_t * sin_t

        log_a = log_l1 * cos2 + log_l2 * sin2
        log_b = (log_l1 - log_l2) * cs
        log_c = log_l1 * sin2 + log_l2 * cos2

        row0 = torch.stack([log_a, log_b], dim=-1)
        row1 = torch.stack([log_b, log_c], dim=-1)
        return torch.stack([row0, row1], dim=-2)

    def compute_spd_riemannian_loss(
        self,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor,
        pred_angles: Optional[torch.Tensor] = None,
        gt_angles: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Log-Euclidean Geodesic Riemannian distance on Sym_2^+:
        d_LE^2(Sigma_1, Sigma_2) = ||log(Sigma_1) - log(Sigma_2)||_F^2
        """
        mu_p, cov_p = self.box_to_2d_gaussian(pred_boxes, pred_angles)
        mu_g, cov_g = self.box_to_2d_gaussian(gt_boxes, gt_angles)

        log_cov_p = self.sym2_matrix_log(cov_p, self.eps)
        log_cov_g = self.sym2_matrix_log(cov_g, self.eps)

        frob_sq = torch.sum((log_cov_p - log_cov_g) ** 2, dim=(-2, -1))
        center_sq = torch.sum((mu_p - mu_g) ** 2, dim=-1)

        geodesic_dist = torch.sqrt(center_sq + 0.1 * frob_sq + self.eps) - math.sqrt(self.eps)
        return 1.0 - torch.exp(-geodesic_dist / self.tau_scale)

    def forward(
        self,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor,
        pred_angles: Optional[torch.Tensor] = None,
        gt_angles: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Unified Probabilistic Box Loss (NWD + KLD + SPD Geodesic).
        """
        if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
            zero = pred_boxes.sum() * 0.0
            return zero, torch.zeros((0,), device=pred_boxes.device)

        loss_nwd, nwd_scores = self.compute_nwd_loss(pred_boxes, gt_boxes)
        loss_kld = self.compute_scale_invariant_kld_loss(pred_boxes, gt_boxes)
        loss_spd = self.compute_spd_riemannian_loss(pred_boxes, gt_boxes, pred_angles, gt_angles)

        combined = (
            self.nwd_weight * loss_nwd
            + self.kld_weight * loss_kld
            + self.spd_weight * loss_spd
        )
        return combined.mean(), nwd_scores
