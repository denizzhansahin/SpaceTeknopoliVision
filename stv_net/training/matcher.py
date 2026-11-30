# stv_net/training/matcher.py
"""
SpaceTeknopoliVision - Hungarian Bipartite Matcher (LAPJV / Kuhn-Munkres).
O(M^2 * Q) optimal one-to-one assignment between prediction queries and ground-truth targets.
"""

from typing import List, Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment


def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Generalized IoU between boxes1 [N, 4] and boxes2 [M, 4] in (x1, y1, x2, y2) format.
    Returns: [N, M] GIoU tensor.
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N, M, 2]

    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]

    union = area1[:, None] + area2 - inter + 1e-7
    iou = inter / union

    # Smallest enclosing box
    enc_lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    enc_rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    enc_area = enc_wh[:, :, 0] * enc_wh[:, :, 1] + 1e-7

    giou = iou - (enc_area - union) / enc_area
    return giou


class HungarianMatcher(nn.Module):
    """
    Computes an assignment between predicted queries and ground-truth targets.
    Cost = cost_class * C_class + cost_bbox * C_bbox + cost_giou * C_giou + cost_nwd * C_nwd
    """

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cost_nwd: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        tau_scale: float = 0.05
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_nwd = cost_nwd
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.tau_scale = tau_scale

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]]
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            pred_logits: [B, Q, num_classes] classification logits
            pred_boxes:  [B, Q, 4] normalized box coords (cx, cy, w, h)
            targets: List of dicts per batch item containing:
                - 'labels': [M] class indices in [0, num_classes-1]
                - 'boxes':  [M, 4] normalized box coords (cx, cy, w, h)
        Returns:
            List of size B, each a tuple of (matched_query_indices, matched_gt_indices)
        """
        bs, num_queries = pred_logits.shape[:2]
        device = pred_logits.device
        out_probs = pred_logits.sigmoid()  # [B, Q, C]

        # Batched vectorized GPU cost matrix construction (single GPU kernel per op instead of B Python iterations)
        sizes = [len(t["labels"]) for t in targets]
        max_m = max(sizes) if sizes else 0
        if max_m == 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return [(empty, empty) for _ in range(bs)]

        tgt_boxes_pad = torch.zeros((bs, max_m, 4), dtype=torch.float32, device=device)
        tgt_labels_pad = torch.zeros((bs, max_m), dtype=torch.int64, device=device)
        for b in range(bs):
            m = sizes[b]
            if m > 0:
                tgt_boxes_pad[b, :m] = targets[b]["boxes"].float()
                tgt_labels_pad[b, :m] = targets[b]["labels"]

        # 1. Batched Classification Focal Cost: [B, Q, max_m]
        idx_exp = tgt_labels_pad.unsqueeze(1).expand(bs, num_queries, max_m)
        p = torch.gather(out_probs, 2, idx_exp).clamp(min=1e-6, max=1.0 - 1e-6)
        pos_cost = -self.focal_alpha * ((1.0 - p) ** self.focal_gamma) * torch.log(p)
        neg_cost = -(1.0 - self.focal_alpha) * (p ** self.focal_gamma) * torch.log(1.0 - p)
        cost_class = pos_cost - neg_cost

        # 2. Batched L1 Box Cost: [B, Q, max_m]
        out_bbox = pred_boxes.float()
        cost_bbox = torch.cdist(out_bbox, tgt_boxes_pad, p=1)

        # 3. Batched GIoU Box Cost: [B, Q, max_m]
        out_xyxy = box_cxcywh_to_xyxy(out_bbox)
        tgt_xyxy = box_cxcywh_to_xyxy(tgt_boxes_pad)
        area1 = (out_xyxy[..., 2] - out_xyxy[..., 0]).clamp(min=0) * (out_xyxy[..., 3] - out_xyxy[..., 1]).clamp(min=0)
        area2 = (tgt_xyxy[..., 2] - tgt_xyxy[..., 0]).clamp(min=0) * (tgt_xyxy[..., 3] - tgt_xyxy[..., 1]).clamp(min=0)
        lt = torch.maximum(out_xyxy[:, :, None, :2], tgt_xyxy[:, None, :, :2])
        rb = torch.minimum(out_xyxy[:, :, None, 2:], tgt_xyxy[:, None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        union = area1[:, :, None] + area2[:, None, :] - inter + 1e-7
        iou = inter / union
        enc_lt = torch.minimum(out_xyxy[:, :, None, :2], tgt_xyxy[:, None, :, :2])
        enc_rb = torch.maximum(out_xyxy[:, :, None, 2:], tgt_xyxy[:, None, :, 2:])
        enc_wh = (enc_rb - enc_lt).clamp(min=0)
        enc_area = enc_wh[..., 0] * enc_wh[..., 1] + 1e-7
        cost_giou = -(iou - (enc_area - union) / enc_area)

        # 4. Batched Normalized Wasserstein Distance (NWD) Cost: [B, Q, max_m]
        if self.cost_nwd > 0.0:
            scale_vec = out_bbox.new_tensor([1.0, 1.0, 0.5, 0.5])
            w2_dist = torch.cdist(out_bbox * scale_vec, tgt_boxes_pad * scale_vec, p=2)
            cost_nwd = 1.0 - torch.exp(-w2_dist / self.tau_scale)
        else:
            cost_nwd = 0.0

        cost_batch = (
            self.cost_bbox * cost_bbox
            + self.cost_class * cost_class
            + self.cost_giou * cost_giou
            + self.cost_nwd * cost_nwd
        )

        # Single batched GPU->CPU transfer (eliminates bs separate CUDA sync stalls)
        cost_np = cost_batch.cpu().numpy()

        indices = []
        empty = torch.empty(0, dtype=torch.int64, device=device)
        for b in range(bs):
            num_gts = sizes[b]
            if num_gts == 0:
                indices.append((empty, empty))
                continue
            row_ind, col_ind = linear_sum_assignment(cost_np[b, :, :num_gts])
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.int64, device=device),
                torch.as_tensor(col_ind, dtype=torch.int64, device=device),
            ))

        return indices
