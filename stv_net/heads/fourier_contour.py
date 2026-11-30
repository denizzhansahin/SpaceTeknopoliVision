"""
SpaceTeknopoliVision (STV) - Differentiable Elliptic Fourier Descriptor (EFD) Contour Head
& Analytical Green-Theorem Polygon Moment / 7 Hu Invariant Analyzer.
"""

import math
from typing import Tuple, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class STVFourierContourHead(nn.Module):
    """
    Differentiable Elliptic Fourier Descriptor (EFD) Contour Prediction Head.
    Predicts N_harm harmonic phasor coefficients (a_n, b_n, c_n, d_n) and DC center (A_0, C_0)
    per object query, reconstructing smooth, non-self-intersecting closed Jordan curves
    via trigonometric basis GEMM in O(1) latency.
    """
    def __init__(
        self,
        d_model: int = 128,
        num_harmonics: int = 8,
        num_contour_points: int = 64
    ):
        super().__init__()
        self.d_model = d_model
        self.num_harmonics = num_harmonics
        self.num_points = num_contour_points

        # Output dimension: 2 (A0, C0 center) + 4 * num_harmonics (a_n, b_n, c_n, d_n)
        out_dim = 2 + 4 * num_harmonics
        self.efd_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, out_dim)
        )

        # Precompute static trigonometric basis matrices [M_pts, N_harm] as buffers
        t = torch.linspace(0.0, 2.0 * math.pi, steps=num_contour_points + 1)[:-1].unsqueeze(1)  # [M_pts, 1]
        n = torch.arange(1, num_harmonics + 1, dtype=torch.float32).unsqueeze(0)                # [1, N_harm]
        angles = t * n  # [M_pts, N_harm]

        self.register_buffer("basis_cos", torch.cos(angles))  # [M_pts, N_harm]
        self.register_buffer("basis_sin", torch.sin(angles))  # [M_pts, N_harm]

        # Sobolev H^1 frequency weights: w_n = 1.0 + 0.25 * n (penalizes high-frequency ringing)
        freq_weights = 1.0 + 0.25 * torch.arange(1, num_harmonics + 1, dtype=torch.float32)
        self.register_buffer("freq_weights", freq_weights.view(1, 1, num_harmonics, 1))

    def forward(
        self,
        queries: torch.Tensor,                    # [B, Q, d_model]
        ref_boxes: Optional[torch.Tensor] = None  # Optional: [B, Q, 4] -> (xc, yc, w, h)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass producing smooth closed polygon coordinates and harmonic coefficients.

        Returns:
            pred_polygons: [B, Q, M_pts, 2] -> Closed contour coordinates (x(t), y(t))
            harmonics:     [B, Q, N_harm, 4] -> (a_n, b_n, c_n, d_n) tensor
        """
        B, Q, _ = queries.shape
        raw_out = self.efd_mlp(queries)  # [B, Q, 2 + 4 * N_harm]

        centers = raw_out[..., :2]  # [B, Q, 2] -> (A_0, C_0)
        harmonics = raw_out[..., 2:].view(B, Q, self.num_harmonics, 4)

        if ref_boxes is not None:
            # Anchor-guided normalized bounds
            box_center = ref_boxes[..., :2]
            box_wh = ref_boxes[..., 2:4].unsqueeze(-2)  # [B, Q, 1, 2]
            centers = box_center + 0.1 * torch.tanh(centers) * ref_boxes[..., 2:4]
            a_n = harmonics[..., 0] * box_wh[..., 0]
            b_n = harmonics[..., 1] * box_wh[..., 0]
            c_n = harmonics[..., 2] * box_wh[..., 1]
            d_n = harmonics[..., 3] * box_wh[..., 1]
        else:
            a_n, b_n, c_n, d_n = harmonics.unbind(dim=-1)

        # Inverse Fourier Synthesis (GEMM):
        # [B, Q, N_harm] @ [N_harm, M_pts] -> [B, Q, M_pts]
        cos_T = self.basis_cos.t()  # [N_harm, M_pts]
        sin_T = self.basis_sin.t()  # [N_harm, M_pts]

        x_t = centers[..., 0:1] + torch.matmul(a_n, cos_T) + torch.matmul(b_n, sin_T)
        y_t = centers[..., 1:2] + torch.matmul(c_n, cos_T) + torch.matmul(d_n, sin_T)

        pred_polygons = torch.stack([x_t, y_t], dim=-1)  # [B, Q, M_pts, 2]
        scaled_harmonics = torch.stack([a_n, b_n, c_n, d_n], dim=-1)
        return pred_polygons, scaled_harmonics

    @staticmethod
    def encode_polygon_to_efd(
        polygon_xy: torch.Tensor,  # [N, V, 2]
        num_harmonics: int = 8,
        eps: float = 1e-7
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Closed-form analytical Kuhl & Giardina integration from polygon vertices [N, V, 2].
        Returns (centers [N, 2], harmonics [N, N_harm, 4]).
        """
        N_poly, V, _ = polygon_xy.shape
        device = polygon_xy.device

        next_xy = torch.roll(polygon_xy, shifts=-1, dims=1)
        delta_xy = next_xy - polygon_xy  # [N, V, 2]
        dx = delta_xy[..., 0]
        dy = delta_xy[..., 1]
        dt = torch.sqrt(dx * dx + dy * dy + eps)  # [N, V]

        t_cum = torch.cumsum(dt, dim=1)  # [N, V]
        T = t_cum[:, -1:].clamp(min=eps)  # [N, 1]
        t_prev = torch.cat([torch.zeros((N_poly, 1), device=device, dtype=polygon_xy.dtype), t_cum[:, :-1]], dim=1)

        # Harmonic indices n = 1 .. N_harm
        n_idx = torch.arange(1, num_harmonics + 1, device=device, dtype=polygon_xy.dtype).view(1, num_harmonics, 1)
        omega = (2.0 * math.pi * n_idx) / T.unsqueeze(1)  # [N, N_harm, 1]

        t_curr_exp = t_cum.unsqueeze(1)   # [N, 1, V]
        t_prev_exp = t_prev.unsqueeze(1)  # [N, 1, V]

        d_cos = torch.cos(omega * t_curr_exp) - torch.cos(omega * t_prev_exp)  # [N, N_harm, V]
        d_sin = torch.sin(omega * t_curr_exp) - torch.sin(omega * t_prev_exp)

        slope_x = (dx / dt).unsqueeze(1)  # [N, 1, V]
        slope_y = (dy / dt).unsqueeze(1)

        scale = T.unsqueeze(1) / (2.0 * (n_idx ** 2) * (math.pi ** 2))  # [N, N_harm, 1]

        a_n = (scale * torch.sum(slope_x * d_cos, dim=-1, keepdim=True)).squeeze(-1)
        b_n = (scale * torch.sum(slope_x * d_sin, dim=-1, keepdim=True)).squeeze(-1)
        c_n = (scale * torch.sum(slope_y * d_cos, dim=-1, keepdim=True)).squeeze(-1)
        d_n = (scale * torch.sum(slope_y * d_sin, dim=-1, keepdim=True)).squeeze(-1)

        target_harmonics = torch.stack([a_n, b_n, c_n, d_n], dim=-1)  # [N, N_harm, 4]
        target_centers = polygon_xy.mean(dim=1)  # [N, 2]
        return target_centers, target_harmonics

    def compute_spectral_contour_loss(
        self,
        pred_polygons: torch.Tensor,     # [N, M_pts, 2]
        pred_harmonics: torch.Tensor,    # [N, N_harm, 4]
        gt_polygons: torch.Tensor        # [N, V, 2]
    ) -> torch.Tensor:
        """
        Parseval Sobolev-Weighted Spectral Loss + Spatial Contour L1 Loss.
        """
        if pred_polygons.numel() == 0 or gt_polygons.numel() == 0:
            return pred_polygons.sum() * 0.0

        with torch.no_grad():
            gt_centers, gt_harmonics = self.encode_polygon_to_efd(gt_polygons, self.num_harmonics)
            cos_T = self.basis_cos.t()
            sin_T = self.basis_sin.t()
            gt_x = gt_centers[:, 0:1] + torch.matmul(gt_harmonics[..., 0], cos_T) + torch.matmul(gt_harmonics[..., 1], sin_T)
            gt_y = gt_centers[:, 1:2] + torch.matmul(gt_harmonics[..., 2], cos_T) + torch.matmul(gt_harmonics[..., 3], sin_T)
            gt_resampled = torch.stack([gt_x, gt_y], dim=-1)

        # 1. Frequency space Sobolev loss
        w = self.freq_weights.squeeze(0).squeeze(0)  # [N_harm, 1]
        loss_freq = F.smooth_l1_loss(pred_harmonics * w, gt_harmonics * w, reduction="mean")

        # 2. Spatial contour L1 loss
        loss_spatial = F.l1_loss(pred_polygons, gt_resampled, reduction="mean")
        return loss_freq + loss_spatial


class GreenHuMomentCalculator:
    """
    Tensorized Analytical Green's Theorem & 7 Hu Invariant Moment Calculator.
    Operates on [N, V, 2] or [V, 2] polygon tensors in pure PyTorch autograd.
    """
    @staticmethod
    def compute_invariants(poly_xy: torch.Tensor, eps: float = 1e-9) -> Dict[str, torch.Tensor]:
        """
        Computes area, centroid, 2D inertia tensor, orientation, eccentricity, circularity,
        and all 7 orthogonal Ming-Kuei Hu invariants.

        Args:
            poly_xy: [N, V, 2] or [V, 2] polygon vertices.
        Returns:
            Dictionary containing computed geometrical tensors.
        """
        orig_dim = poly_xy.dim()
        if orig_dim == 2:
            poly_xy = poly_xy.unsqueeze(0)  # [1, V, 2]

        x0 = poly_xy[..., 0]
        y0 = poly_xy[..., 1]
        x1 = torch.roll(x0, shifts=-1, dims=-1)
        y1 = torch.roll(y0, shifts=-1, dims=-1)

        dx = x1 - x0
        dy = y1 - y0
        perim = torch.sum(torch.sqrt(dx * dx + dy * dy + eps), dim=-1)

        ci = x0 * y1 - x1 * y0  # [N, V]
        signed_area = 0.5 * torch.sum(ci, dim=-1)
        sgn = torch.where(signed_area >= 0.0, torch.ones_like(signed_area), -torch.ones_like(signed_area))
        m00 = torch.abs(signed_area).clamp(min=eps)

        m10 = sgn * torch.sum((x0 + x1) * ci, dim=-1) / 6.0
        m01 = sgn * torch.sum((y0 + y1) * ci, dim=-1) / 6.0
        cx = m10 / m00
        cy = m01 / m00

        x0_2 = x0 * x0
        x1_2 = x1 * x1
        x0x1 = x0 * x1
        y0_2 = y0 * y0
        y1_2 = y1 * y1
        y0y1 = y0 * y1

        m20 = sgn * torch.sum((x0_2 + x0x1 + x1_2) * ci, dim=-1) / 12.0
        m02 = sgn * torch.sum((y0_2 + y0y1 + y1_2) * ci, dim=-1) / 12.0
        m11 = sgn * torch.sum((x0 * (2.0 * y0 + y1) + x1 * (y0 + 2.0 * y1)) * ci, dim=-1) / 24.0

        m30 = sgn * torch.sum((x0 + x1) * (x0_2 + x1_2) * ci, dim=-1) / 20.0
        m03 = sgn * torch.sum((y0 + y1) * (y0_2 + y1_2) * ci, dim=-1) / 20.0
        m21 = sgn * torch.sum((x0_2 * (3.0 * y0 + y1) + 2.0 * x0x1 * (y0 + y1) + x1_2 * (y0 + 3.0 * y1)) * ci, dim=-1) / 60.0
        m12 = sgn * torch.sum((y0_2 * (3.0 * x0 + x1) + 2.0 * y0y1 * (x0 + x1) + y1_2 * (x0 + 3.0 * x1)) * ci, dim=-1) / 60.0

        # Steiner Central Moments (mu_pq)
        mu20 = m20 - cx * m10
        mu02 = m02 - cy * m01
        mu11 = m11 - cx * m01

        mu30 = m30 - 3.0 * cx * m20 + 2.0 * (cx ** 2) * m10
        mu03 = m03 - 3.0 * cy * m02 + 2.0 * (cy ** 2) * m01
        mu21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * (cx ** 2) * m01
        mu12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * (cy ** 2) * m10

        diff_20_02 = mu20 - mu02
        sum_20_02 = mu20 + mu02
        delta = torch.sqrt(diff_20_02 ** 2 + 4.0 * (mu11 ** 2) + eps)

        lam_max = ((sum_20_02 + delta) / (2.0 * m00)).clamp(min=eps)
        lam_min = ((sum_20_02 - delta) / (2.0 * m00)).clamp(min=eps)

        orientation = 0.5 * torch.atan2(2.0 * mu11, diff_20_02 + eps)
        eccentricity = torch.sqrt((1.0 - lam_min / lam_max).clamp(min=0.0))
        circularity = (4.0 * math.pi * m00) / (perim * perim + eps)

        # Scale-Invariant Normalized Central Moments (eta_pq)
        inv_m00_2 = 1.0 / (m00 * m00)
        inv_m00_2p5 = 1.0 / torch.pow(m00, 2.5)

        n20 = mu20 * inv_m00_2
        n02 = mu02 * inv_m00_2
        n11 = mu11 * inv_m00_2

        n30 = mu30 * inv_m00_2p5
        n03 = mu03 * inv_m00_2p5
        n21 = mu21 * inv_m00_2p5
        n12 = mu12 * inv_m00_2p5

        # 7 Orthogonal Hu Invariants
        t1 = n30 - 3.0 * n12
        t2 = 3.0 * n21 - n03
        u1 = n30 + n12
        u2 = n21 + n03
        u1_sq = u1 * u1
        u2_sq = u2 * u2

        hu1 = n20 + n02
        hu2 = (n20 - n02) ** 2 + 4.0 * (n11 ** 2)
        hu3 = t1 * t1 + t2 * t2
        hu4 = u1_sq + u2_sq
        hu5 = t1 * u1 * (u1_sq - 3.0 * u2_sq) + t2 * u2 * (3.0 * u1_sq - u2_sq)
        hu6 = (n20 - n02) * (u1_sq - u2_sq) + 4.0 * n11 * u1 * u2
        hu7 = t2 * u1 * (u1_sq - 3.0 * u2_sq) - t1 * u2 * (3.0 * u1_sq - u2_sq)

        hu_all = torch.stack([hu1, hu2, hu3, hu4, hu5, hu6, hu7], dim=-1)  # [N, 7]

        # Log-scaled signature
        s = torch.sign(hu_all)
        log_hu = -s * torch.log10(torch.abs(hu_all) + 1e-30)

        out = {
            "area": m00 if orig_dim == 3 else m00.squeeze(0),
            "perimeter": perim if orig_dim == 3 else perim.squeeze(0),
            "circularity": circularity if orig_dim == 3 else circularity.squeeze(0),
            "centroid": torch.stack([cx, cy], dim=-1) if orig_dim == 3 else torch.stack([cx, cy], dim=-1).squeeze(0),
            "orientation_rad": orientation if orig_dim == 3 else orientation.squeeze(0),
            "orientation_deg": orientation * (180.0 / math.pi) if orig_dim == 3 else orientation.squeeze(0) * (180.0 / math.pi),
            "eccentricity": eccentricity if orig_dim == 3 else eccentricity.squeeze(0),
            "major_axis_length": 4.0 * torch.sqrt(lam_max) if orig_dim == 3 else (4.0 * torch.sqrt(lam_max)).squeeze(0),
            "minor_axis_length": 4.0 * torch.sqrt(lam_min) if orig_dim == 3 else (4.0 * torch.sqrt(lam_min)).squeeze(0),
            "hu_moments": hu_all if orig_dim == 3 else hu_all.squeeze(0),
            "log_hu": log_hu if orig_dim == 3 else log_hu.squeeze(0)
        }
        return out
