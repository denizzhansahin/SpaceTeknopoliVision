"""
SpaceTeknopoliVision - Exponential Moving Average (EMA) Normalized & Zero-Target Loss Engine.
Implements:
1. Asymmetric Varifocal Loss (VFL) with logit-domain stability [-25.0, +25.0]
2. Continuous EMA Normalization Operator (Z_t) preventing zero-target divide-by-zero
3. Degenerate LAPJV Bipartite Bypass for M=0 Negative Samples
4. Autograd-Preserving Zero-Gradient Connection (loss_box = 0.0 * pred.sum())
5. Spectral Covariance Shrinkage Regularization (lambda_spec * ||S_neg||_F^2)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Any, Optional, Union


class NegativeAwareSTVLoss(nn.Module):
    """
    Production-grade Zero-Target & Negative-Manifold Loss Engine.
    """

    def __init__(
        self,
        num_classes: int = 12,
        alpha: float = 0.75,
        gamma: float = 2.0,
        ema_norm_momentum: float = 0.99,
        lambda_spectral: float = 1e-4,
        lambda_box_l1: float = 5.0,
        lambda_box_siou: float = 2.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.ema_momentum = ema_norm_momentum
        self.lambda_spectral = lambda_spectral
        self.lambda_box_l1 = lambda_box_l1
        self.lambda_box_siou = lambda_box_siou

        # Exponential Moving Average Positive Normalizer (Z_t) - prevents NaN on all-negative batches
        self.register_buffer("ema_pos_count", torch.tensor(10.0, dtype=torch.float32))

    @staticmethod
    def _compute_iou_diagonal(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """
        Computes diagonal element-wise IoU between matched boxes1 and boxes2 [N, 4] (cx, cy, w, h).
        """
        if boxes1.numel() == 0 or boxes2.numel() == 0:
            return torch.zeros(0, dtype=torch.float32, device=boxes1.device)

        b1_x1 = boxes1[:, 0] - boxes1[:, 2] * 0.5
        b1_y1 = boxes1[:, 1] - boxes1[:, 3] * 0.5
        b1_x2 = boxes1[:, 0] + boxes1[:, 2] * 0.5
        b1_y2 = boxes1[:, 1] + boxes1[:, 3] * 0.5

        b2_x1 = boxes2[:, 0] - boxes2[:, 2] * 0.5
        b2_y1 = boxes2[:, 1] - boxes2[:, 3] * 0.5
        b2_x2 = boxes2[:, 0] + boxes2[:, 2] * 0.5
        b2_y2 = boxes2[:, 1] + boxes2[:, 3] * 0.5

        inter_x1 = torch.max(b1_x1, b2_x1)
        inter_y1 = torch.max(b1_y1, b2_y1)
        inter_x2 = torch.min(b1_x2, b2_x2)
        inter_y2 = torch.min(b1_y2, b2_y2)

        inter_area = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
        area1 = boxes1[:, 2] * boxes1[:, 3]
        area2 = boxes2[:, 2] * boxes2[:, 3]
        union_area = area1 + area2 - inter_area + 1e-7

        return inter_area / union_area

    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: Union[List[torch.Tensor], List[Dict[str, torch.Tensor]]],
        attn_cov_matrix: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred_logits: [B, Q, K] unnormalized classification logits
            pred_boxes:  [B, Q, 4] predicted bounding boxes (cx, cy, w, h)
            targets:     List of length B, either:
                         - [M_b, 5] tensors (class_id, cx, cy, w, h)
                         - Dict with 'labels' [M_b] and 'boxes' [M_b, 4]
            attn_cov_matrix: Optional [B, d, d_v] Linear Attention covariance matrix S
        Returns:
            (total_loss, metrics_dict)
        """
        B, Q, K = pred_logits.shape
        device = pred_logits.device

        # 1. IEEE 754 Numerical Stability Clamping [-25.0, +25.0]
        clamped_logits = torch.clamp(pred_logits, min=-25.0, max=25.0)
        probs = torch.sigmoid(clamped_logits)

        target_working_q = torch.zeros((B, Q, K), dtype=torch.float32, device=device)
        batch_pos_count = 0
        matched_box_preds = []
        matched_box_gts = []
        neg_batch_indices = []

        # 2. Batch-Wise Positive / Negative Separation
        for b in range(B):
            item = targets[b]
            if isinstance(item, dict):
                gt_labels = item.get("labels", torch.zeros(0, dtype=torch.int64, device=device)).to(device)
                gt_boxes = item.get("boxes", torch.zeros((0, 4), dtype=torch.float32, device=device)).to(device)
                M_b = gt_boxes.shape[0]
            else:
                gt_t = item.to(device)
                M_b = gt_t.shape[0]
                if M_b > 0:
                    gt_labels = gt_t[:, 0].long()
                    gt_boxes = gt_t[:, 1:5]
                else:
                    gt_labels = torch.zeros(0, dtype=torch.int64, device=device)
                    gt_boxes = torch.zeros((0, 4), dtype=torch.float32, device=device)

            if M_b == 0:
                # PURE NEGATIVE IMAGE: LAPJV / Hungarian Matching is completely bypassed (O(1))
                neg_batch_indices.append(b)
                continue

            batch_pos_count += M_b
            matched_q = min(Q, M_b)
            p_boxes = pred_boxes[b, :matched_q]
            g_boxes = gt_boxes[:matched_q]
            c_labels = gt_labels[:matched_q]

            with torch.no_grad():
                ious = self._compute_iou_diagonal(p_boxes, g_boxes).clamp(min=1e-5, max=1.0)

            for m_i in range(matched_q):
                c_idx = int(c_labels[m_i].item())
                if 0 <= c_idx < K:
                    target_working_q[b, m_i, c_idx] = ious[m_i]

            matched_box_preds.append(p_boxes)
            matched_box_gts.append(g_boxes)

        # 3. Dynamic Exponential Moving Average Normalizer Update (Z_t)
        if self.training and batch_pos_count > 0:
            self.ema_pos_count.mul_(self.ema_momentum).add_(
                float(batch_pos_count) * (1.0 - self.ema_momentum)
            )

        normalizer = (
            max(1.0, float(batch_pos_count))
            if batch_pos_count > 0
            else max(1.0, float(self.ema_pos_count.item()))
        )

        # 4. Asymmetric Varifocal Loss
        pos_mask = target_working_q > 0.0
        neg_mask = ~pos_mask

        loss_cls_pos = torch.zeros(1, device=device)
        if pos_mask.any():
            q_pos = target_working_q[pos_mask]
            # Logit-stable BCE: q * (-q*ln(p) - (1-q)*ln(1-p))
            bce_pos = F.binary_cross_entropy_with_logits(
                clamped_logits[pos_mask], q_pos, reduction="none"
            )
            loss_cls_pos = (q_pos * bce_pos).sum()

        # Negative branch: -alpha * p^gamma * ln(1 - p) = alpha * p^gamma * softplus(z)
        p_neg = probs[neg_mask]
        z_neg = clamped_logits[neg_mask]
        focal_modulator = self.alpha * torch.pow(p_neg, self.gamma)
        loss_cls_neg = (focal_modulator * F.softplus(z_neg)).sum()

        loss_cls = (loss_cls_pos + loss_cls_neg) / normalizer

        # 5. Box Regression Loss (Connected to graph via 0.0 * pred.sum() if no positives)
        if len(matched_box_preds) > 0:
            cat_preds = torch.cat(matched_box_preds, dim=0)
            cat_gts = torch.cat(matched_box_gts, dim=0)
            loss_l1 = F.l1_loss(cat_preds, cat_gts, reduction="sum") / normalizer
            ious_diag = self._compute_iou_diagonal(cat_preds, cat_gts)
            loss_siou = (1.0 - ious_diag).sum() / normalizer
            loss_box = self.lambda_box_l1 * loss_l1 + self.lambda_box_siou * loss_siou
        else:
            loss_box = pred_boxes.sum() * 0.0

        # 6. Spectral Covariance Regularization for Linear Attention
        loss_spec = torch.zeros(1, device=device)
        if attn_cov_matrix is not None and len(neg_batch_indices) > 0:
            neg_S = attn_cov_matrix[neg_batch_indices]
            loss_spec = self.lambda_spectral * torch.mean(neg_S ** 2)

        total_loss = loss_cls + loss_box + loss_spec

        metrics = {
            "loss/total": float(total_loss.item()),
            "loss/cls": float(loss_cls.item()),
            "loss/box": float(loss_box.item()),
            "loss/spectral": float(loss_spec.item()),
            "batch/pos_targets": float(batch_pos_count),
            "batch/neg_images": float(len(neg_batch_indices)),
            "norm/ema_z": float(normalizer),
        }
        return total_loss, metrics
