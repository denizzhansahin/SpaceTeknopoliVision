"""
STVNet v3 Calibrated Loss Engine:
  - TaskAlignedAssigner (TAL): t = s^alpha * IoU^beta (alpha=0.5, beta=6.0)
      * One-to-Many (o2m): top-10 candidates per GT box for rich backbone gradients.
      * One-to-One  (o2o): strictly top-1 exclusive candidate per GT box (conflict-resolved
        by highest alignment metric t) -> duplicate boxes receive direct negative penalty (0)!
  - Calibrated Varifocal Loss (VFL): aligns classification score directly to exact box IoU
    (q = IoU for positives, 0 for negatives) with optional per-class inverse-sqrt weights,
    eliminating conf=0.25 dependency so true fruits score 0.75-0.90 and background <0.10.
  - CIoU + Distribution Focal Loss (DFL, reg_max=16) for crisp bounding boxes in dense clusters.
  - Total Loss: L_total = L_o2m + L_o2o (each: 7.5*CIoU + 1.0*VFL + 1.5*DFL).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _pairwise_iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """b1: [N, 4] xyxy, b2: [M, 4] xyxy -> [N, M] IoU."""
    x1 = torch.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = torch.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = torch.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = torch.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    a1 = (b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0)
    a2 = (b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0)
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-7)


def _pairwise_nwd(b1: torch.Tensor, b2: torch.Tensor, c_nwd: float = 12.8) -> torch.Tensor:
    """
    2D Normalized Gaussian Wasserstein Distance similarity in (0, 1] for tiny (<32x32 px) objects.
    Provides smooth positive alignment even when initial tiny-box IoU == 0.
    """
    cx1 = 0.5 * (b1[:, 0:1] + b1[:, 2:3])
    cy1 = 0.5 * (b1[:, 1:2] + b1[:, 3:4])
    w1 = (b1[:, 2:3] - b1[:, 0:1]).clamp(min=1e-4)
    h1 = (b1[:, 3:4] - b1[:, 1:2]).clamp(min=1e-4)

    cx2 = 0.5 * (b2[None, :, 0] + b2[None, :, 2])
    cy2 = 0.5 * (b2[None, :, 1] + b2[None, :, 3])
    w2 = (b2[None, :, 2] - b2[None, :, 0]).clamp(min=1e-4)
    h2 = (b2[None, :, 3] - b2[None, :, 1]).clamp(min=1e-4)

    w2_sq = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2) + 0.25 * ((w1 - w2).pow(2) + (h1 - h2).pow(2))
    return torch.exp(-torch.sqrt(w2_sq + 1e-7) / float(c_nwd))


def _ciou_loss(pred_xyxy: torch.Tensor, tgt_xyxy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Element-wise CIoU loss and IoU for matched pairs [K, 4] xyxy."""
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    gx1, gy1, gx2, gy2 = tgt_xyxy.unbind(-1)

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    pw = (px2 - px1).clamp(min=1e-6)
    ph = (py2 - py1).clamp(min=1e-6)
    gw = (gx2 - gx1).clamp(min=1e-6)
    gh = (gy2 - gy1).clamp(min=1e-6)
    union = pw * ph + gw * gh - inter + 1e-7
    iou = inter / union

    # Enclosing box diagonal
    cx1 = torch.minimum(px1, gx1)
    cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2)
    cy2 = torch.maximum(py2, gy2)
    c2 = (cx2 - cx1).pow(2) + (cy2 - cy1).pow(2) + 1e-7

    # Center distance squared
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    rho2 = (pcx - gcx).pow(2) + (pcy - gcy).pow(2)

    # Aspect ratio consistency
    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + 1e-7)

    ciou = iou - (rho2 / c2 + alpha * v)
    return (1.0 - ciou).clamp(min=0.0, max=2.0), iou.clamp(min=0.0, max=1.0)


def _dfl_loss(pred_dist: torch.Tensor, target_ltrb: torch.Tensor, reg_max: int = 16) -> torch.Tensor:
    """
    Distribution Focal Loss:
      pred_dist:   [K, 4 * reg_max] logits
      target_ltrb: [K, 4] continuous target distances in stride units, clamped to [0, reg_max - 1.01]
    """
    target = target_ltrb.clamp(min=0.0, max=float(reg_max) - 1.01)
    tl = target.long()                      # left bin
    tr = tl + 1                             # right bin
    wl = tr.float() - target                # weight for left bin
    wr = 1.0 - wl                           # weight for right bin

    logits = pred_dist.view(-1, reg_max)
    ce_l = F.cross_entropy(logits, tl.view(-1), reduction="none") * wl.view(-1)
    ce_r = F.cross_entropy(logits, tr.view(-1), reduction="none") * wr.view(-1)
    return (ce_l + ce_r).view(-1, 4).mean(dim=-1)


class TaskAlignedAssigner:
    """
    Task-Aligned Label Assigner supporting both:
      - One-to-Many (topk=10): rich multi-anchor supervision
      - One-to-One  (topk=1, exclusive=True): strictly 1 anchor per GT, eliminating duplicate boxes!
    Alignment score: t = s^alpha * IoU^beta (alpha=0.5, beta=6.0).
    """

    def __init__(self, topk: int = 10, alpha: float = 0.5, beta: float = 6.0, exclusive: bool = False):
        self.topk = int(topk)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.exclusive = bool(exclusive)

    @torch.no_grad()
    def assign(
        self,
        pred_scores: torch.Tensor,  # [N, C] probabilities (sigmoid)
        pred_xyxy: torch.Tensor,    # [N, 4] pixel xyxy
        anchors: torch.Tensor,      # [N, 2] pixel (x, y)
        gt_xyxy: torch.Tensor,      # [M, 4] pixel xyxy
        gt_labels: torch.Tensor,    # [M] int64
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          pos_mask:    [N] bool
          matched_gt:  [N] int64 (index into gt_xyxy for positives)
          target_iou:  [N] float32 exact IoU quality target for positives (0 for negatives)
        """
        n = pred_xyxy.shape[0]
        m = gt_xyxy.shape[0]
        device = pred_xyxy.device

        pos_mask = torch.zeros(n, dtype=torch.bool, device=device)
        matched_gt = torch.zeros(n, dtype=torch.long, device=device)
        target_iou = torch.zeros(n, dtype=torch.float32, device=device)
        if m == 0:
            return pos_mask, matched_gt, target_iou

        # 1. Anchor centers inside GT boxes: [N, M]
        ax = anchors[:, 0:1]
        ay = anchors[:, 1:2]
        in_gt = (
            (ax >= gt_xyxy[None, :, 0])
            & (ax <= gt_xyxy[None, :, 2])
            & (ay >= gt_xyxy[None, :, 1])
            & (ay <= gt_xyxy[None, :, 3])
        )
        # Fallback: if a tiny GT box misses all anchor centers, allow its nearest anchor
        empty_gt = ~in_gt.any(dim=0)
        if empty_gt.any():
            g_cx = 0.5 * (gt_xyxy[:, 0] + gt_xyxy[:, 2])
            g_cy = 0.5 * (gt_xyxy[:, 1] + gt_xyxy[:, 3])
            dist2 = (ax - g_cx[None, :]).pow(2) + (ay - g_cy[None, :]).pow(2)
            nearest = dist2.argmin(dim=0)
            for gi in torch.where(empty_gt)[0]:
                in_gt[nearest[gi], gi] = True

        # 2. Pairwise IoU + Small-Object NWD Hybrid (<32x32 px) & alignment metric t = s^alpha * geom^beta
        ious = _pairwise_iou(pred_xyxy, gt_xyxy).clamp(min=0.0, max=1.0)
        gt_w = (gt_xyxy[:, 2] - gt_xyxy[:, 0]).clamp(min=1e-4)
        gt_h = (gt_xyxy[:, 3] - gt_xyxy[:, 1]).clamp(min=1e-4)
        gt_scale = torch.sqrt(gt_w * gt_h)  # [M]
        small_blend = ((1.0 - gt_scale / 32.0).clamp(min=0.0, max=1.0) * 0.45).unsqueeze(0)  # [1, M]
        if (small_blend > 0.0).any():
            nwds = _pairwise_nwd(pred_xyxy, gt_xyxy, c_nwd=12.8)
            geom_sim = (1.0 - small_blend) * ious + small_blend * nwds
            qual_mat = torch.maximum(ious, 0.25 * small_blend * nwds)
        else:
            geom_sim = ious
            qual_mat = ious

        cls_probs = pred_scores[:, gt_labels.clamp(min=0, max=pred_scores.shape[1] - 1)]  # [N, M]
        align_metric = (cls_probs.clamp(min=1e-6).pow(self.alpha)) * (geom_sim.clamp(min=1e-6).pow(self.beta))
        align_metric = align_metric * in_gt.float()

        if self.exclusive:
            # One-to-One strictly exclusive greedy/optimal assignment (1 anchor per GT, 1 GT per anchor)
            # Sort GTs by their best available alignment score descending
            used_anchors = torch.zeros(n, dtype=torch.bool, device=device)
            gt_best_vals = align_metric.max(dim=0).values
            gt_order = torch.argsort(gt_best_vals, descending=True)
            for gi in gt_order.tolist():
                col = align_metric[:, gi].clone()
                col[used_anchors] = -1.0
                best_a = int(col.argmax().item())
                if col[best_a] >= 0.0:
                    used_anchors[best_a] = True
                    pos_mask[best_a] = True
                    matched_gt[best_a] = gi
                    target_iou[best_a] = qual_mat[best_a, gi]
            return pos_mask, matched_gt, target_iou

        # One-to-Many: top-K anchors per GT
        k = min(self.topk, n)
        topk_vals, topk_idx = torch.topk(align_metric, k=k, dim=0)  # [K, M]
        assign_mat = torch.zeros((n, m), dtype=torch.bool, device=device)
        assign_mat.scatter_(0, topk_idx, topk_vals > 0.0)

        # Ensure every GT has at least 1 positive anchor
        gt_has_pos = assign_mat.any(dim=0)
        if not gt_has_pos.all():
            for gi in torch.where(~gt_has_pos)[0]:
                best_a = int(align_metric[:, gi].argmax().item())
                assign_mat[best_a, gi] = True

        # If an anchor matches >1 GT, keep the GT with highest geometric similarity
        anchor_gt_counts = assign_mat.sum(dim=1)
        if (anchor_gt_counts > 1).any():
            masked_iou = torch.where(assign_mat, geom_sim, torch.full_like(geom_sim, -1.0))
            best_gt_for_a = masked_iou.argmax(dim=1)
            multi_mask = anchor_gt_counts > 1
            assign_mat[multi_mask] = False
            assign_mat[multi_mask, best_gt_for_a[multi_mask]] = True

        pos_mask = assign_mat.any(dim=1)
        if pos_mask.any():
            matched_gt[pos_mask] = assign_mat[pos_mask].float().argmax(dim=1)
            pos_indices = torch.where(pos_mask)[0]
            target_iou[pos_mask] = qual_mat[pos_indices, matched_gt[pos_mask]]
        return pos_mask, matched_gt, target_iou


class STVNetV3Loss(nn.Module):
    """
    Dual-Head Calibrated Loss for STVNet v3:
      L_total = L_o2m + L_o2o
    Each branch uses:
      - Calibrated Varifocal Loss (VFL) with exact IoU quality targets & optional class weights
      - CIoU Box Loss (lambda_box = 7.5)
      - Distribution Focal Loss (DFL, reg_max=16, lambda_dfl = 1.5)
    """

    def __init__(
        self,
        num_classes: int = 4,
        reg_max: int = 16,
        lambda_box: float = 7.5,
        lambda_cls: float = 1.0,
        lambda_dfl: float = 1.5,
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        o2m_topk: int = 10,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.reg_max = int(reg_max)
        self.lambda_box = float(lambda_box)
        self.lambda_cls = float(lambda_cls)
        self.lambda_dfl = float(lambda_dfl)
        self.vfl_alpha = float(vfl_alpha)
        self.vfl_gamma = float(vfl_gamma)

        self.o2m_assigner = TaskAlignedAssigner(topk=o2m_topk, alpha=0.5, beta=6.0, exclusive=False)
        self.o2o_assigner = TaskAlignedAssigner(topk=1, alpha=0.5, beta=6.0, exclusive=True)

        self.register_buffer(
            "class_weights",
            class_weights.float() if class_weights is not None else torch.ones(max(1, num_classes), dtype=torch.float32),
        )

    def set_class_weights(self, weights: torch.Tensor) -> None:
        self.class_weights = weights.detach().to(device=self.class_weights.device, dtype=torch.float32)

    def _compute_branch_loss(
        self,
        pred_logits: torch.Tensor,  # [B, N, C]
        pred_dist: torch.Tensor,    # [B, N, 4*reg_max]
        pred_boxes: torch.Tensor,   # [B, N, 4] normalized cxcywh
        anchors: torch.Tensor,      # [N, 2] pixels
        strides: torch.Tensor,      # [N, 1] pixels
        img_hw: Tuple[int, int],
        targets: List[Dict[str, torch.Tensor]],
        assigner: TaskAlignedAssigner,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, n, c = pred_logits.shape
        device = pred_logits.device
        img_h, img_w = float(img_hw[0]), float(img_hw[1])
        scale_xyxy = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=torch.float32)

        pred_probs_det = pred_logits.detach().sigmoid()
        pred_xyxy_all = _cxcywh_to_xyxy(pred_boxes) * scale_xyxy  # [B, N, 4] pixels

        target_scores = torch.zeros((bs, n, c), device=device, dtype=torch.float32)
        pos_label_mask = torch.zeros((bs, n, c), device=device, dtype=torch.float32)

        box_losses = []
        dfl_losses = []
        pos_weights_list = []

        for b in range(bs):
            gt_boxes_norm = targets[b].get("boxes", torch.zeros((0, 4), device=device)).to(device=device, dtype=torch.float32)
            gt_labels = targets[b].get("labels", torch.zeros((0,), device=device, dtype=torch.long)).to(device=device, dtype=torch.long)
            if len(gt_boxes_norm) == 0:
                continue

            gt_xyxy = _cxcywh_to_xyxy(gt_boxes_norm) * scale_xyxy
            pos_mask, matched_gt, target_iou = assigner.assign(
                pred_scores=pred_probs_det[b],
                pred_xyxy=pred_xyxy_all[b].detach(),
                anchors=anchors,
                gt_xyxy=gt_xyxy,
                gt_labels=gt_labels,
            )

            if pos_mask.any():
                p_idx = torch.where(pos_mask)[0]
                g_idx = matched_gt[p_idx]
                g_cls = gt_labels[g_idx].clamp(min=0, max=c - 1)
                q_iou = target_iou[p_idx].clamp(min=0.0, max=1.0)

                target_scores[b, p_idx, g_cls] = q_iou
                pos_label_mask[b, p_idx, g_cls] = 1.0

                # Box CIoU loss on matched pairs
                ciou_l, _ = _ciou_loss(pred_xyxy_all[b, p_idx], gt_xyxy[g_idx])
                # DFL target ltrb in stride units
                anc_p = anchors[p_idx]
                str_p = strides[p_idx].squeeze(-1).clamp(min=1.0)
                t_l = (anc_p[:, 0] - gt_xyxy[g_idx, 0]) / str_p
                t_t = (anc_p[:, 1] - gt_xyxy[g_idx, 1]) / str_p
                t_r = (gt_xyxy[g_idx, 2] - anc_p[:, 0]) / str_p
                t_b = (gt_xyxy[g_idx, 3] - anc_p[:, 1]) / str_p
                tgt_ltrb = torch.stack([t_l, t_t, t_r, t_b], dim=-1)
                dfl_l = _dfl_loss(pred_dist[b, p_idx], tgt_ltrb, reg_max=self.reg_max)

                w_box = q_iou.detach().clamp(min=0.1)
                box_losses.append((ciou_l * w_box).sum())
                dfl_losses.append((dfl_l * w_box).sum())
                pos_weights_list.append(w_box.sum())

        # Calibrated Varifocal Loss (VFL) with optional per-class positive balance weights
        pred_prob = pred_logits.sigmoid()
        cls_w = self.class_weights.to(device=device, dtype=torch.float32)
        if cls_w.numel() == c:
            pos_w = target_scores * pos_label_mask * cls_w.view(1, 1, c)
        else:
            pos_w = target_scores * pos_label_mask

        neg_w = self.vfl_alpha * pred_prob.pow(self.vfl_gamma) * (1.0 - pos_label_mask)
        vfl_weight = neg_w + pos_w
        bce = F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction="none")
        norm = target_scores.sum().clamp(min=1.0)
        loss_vfl = (bce * vfl_weight).sum() / norm

        if box_losses:
            box_norm = torch.stack(pos_weights_list).sum().clamp(min=1.0)
            loss_box = torch.stack(box_losses).sum() / box_norm
            loss_dfl = torch.stack(dfl_losses).sum() / box_norm
        else:
            loss_box = pred_logits.sum() * 0.0
            loss_dfl = pred_logits.sum() * 0.0

        return loss_vfl, loss_box, loss_dfl

    def _compute_eval_loss(
        self,
        pred_logits: torch.Tensor,  # [B, K, C]
        pred_boxes: torch.Tensor,   # [B, K, 4] normalized cxcywh
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Lightweight validation loss when STVNetV3 runs in NMS-Free eval() mode."""
        bs, k, c = pred_logits.shape
        device = pred_logits.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        logits_f = pred_logits.float()
        target_scores = torch.zeros((bs, k, c), device=device, dtype=torch.float32)
        pos_label_mask = torch.zeros((bs, k, c), device=device, dtype=torch.float32)
        box_losses = []
        pos_weights = []

        for b in range(bs):
            gt_boxes = targets[b].get("boxes", torch.zeros((0, 4), device=device)).to(device=device, dtype=torch.float32)
            gt_labels = targets[b].get("labels", torch.zeros((0,), dtype=torch.long, device=device)).to(device=device, dtype=torch.long)
            if gt_boxes.numel() == 0:
                continue
            pb_xyxy = _cxcywh_to_xyxy(pred_boxes[b].float())
            gb_xyxy = _cxcywh_to_xyxy(gt_boxes)
            ious = _pairwise_iou(pb_xyxy, gb_xyxy)  # [K, M]
            best_k = ious.argmax(dim=0)             # [M]
            best_iou = ious[best_k, torch.arange(len(gt_boxes), device=device)].clamp(0.0, 1.0)
            g_cls = gt_labels.clamp(0, c - 1)
            for gi in range(len(gt_boxes)):
                ki = int(best_k[gi].item())
                ci = int(g_cls[gi].item())
                target_scores[b, ki, ci] = torch.maximum(target_scores[b, ki, ci], best_iou[gi])
                pos_label_mask[b, ki, ci] = 1.0
            ciou_l, _ = _ciou_loss(pb_xyxy[best_k], gb_xyxy)
            w_box = best_iou.detach().clamp(min=0.1)
            box_losses.append((ciou_l * w_box).sum())
            pos_weights.append(w_box.sum())

        pred_prob = logits_f.sigmoid()
        cls_w = self.class_weights.to(device=device, dtype=torch.float32)
        pos_w = target_scores * pos_label_mask * (cls_w.view(1, 1, c) if cls_w.numel() == c else 1.0)
        neg_w = self.vfl_alpha * pred_prob.pow(self.vfl_gamma) * (1.0 - pos_label_mask)
        bce = F.binary_cross_entropy_with_logits(logits_f, target_scores, reduction="none")
        vfl_out = (bce * (neg_w + pos_w)).sum() / target_scores.sum().clamp(min=1.0)

        if box_losses:
            box_out = torch.stack(box_losses).sum() / torch.stack(pos_weights).sum().clamp(min=1.0)
        else:
            box_out = zero

        loss_total = self.lambda_cls * vfl_out + self.lambda_box * box_out
        return {
            "loss_total": loss_total,
            "loss_vfl": vfl_out,
            "loss_l1": zero,
            "loss_siou": box_out,
            "loss_mask_bce": zero,
            "loss_mask_dice": zero,
            "loss_o2m": zero,
            "loss_o2o": loss_total.detach(),
            "loss_dfl": zero,
        }

    def forward(
        self,
        outputs,
        targets: List[Dict[str, torch.Tensor]],
        enable_segmentation: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        head_out = outputs.dn_outputs if hasattr(outputs, "dn_outputs") and outputs.dn_outputs is not None else None
        if head_out is None or not isinstance(head_out, dict) or "anchors" not in head_out:
            # Validation / eval() path: outputs is STVNetOutput with Top-K NMS-Free predictions
            if hasattr(outputs, "pred_obj_logits") and hasattr(outputs, "pred_boxes"):
                return self._compute_eval_loss(outputs.pred_obj_logits, outputs.pred_boxes, targets)
            head_out = outputs
        anchors = head_out["anchors"]
        strides = head_out["strides"]
        img_hw = head_out["img_hw"]

        device = head_out["o2m_logits"].device
        autocast_dev = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            vfl_o2m, box_o2m, dfl_o2m = self._compute_branch_loss(
                head_out["o2m_logits"].float(),
                head_out["o2m_dist"].float(),
                head_out["o2m_boxes"].float(),
                anchors.float(),
                strides.float(),
                img_hw,
                targets,
                self.o2m_assigner,
            )
            vfl_o2o, box_o2o, dfl_o2o = self._compute_branch_loss(
                head_out["o2o_logits"].float(),
                head_out["o2o_dist"].float(),
                head_out["o2o_boxes"].float(),
                anchors.float(),
                strides.float(),
                img_hw,
                targets,
                self.o2o_assigner,
            )

        loss_o2m = self.lambda_cls * vfl_o2m + self.lambda_box * box_o2m + self.lambda_dfl * dfl_o2m
        loss_o2o = self.lambda_cls * vfl_o2o + self.lambda_box * box_o2o + self.lambda_dfl * dfl_o2o
        loss_total = loss_o2m + loss_o2o

        zero_mask = torch.zeros((), device=loss_total.device, dtype=loss_total.dtype)
        return {
            "loss_total": loss_total,
            "loss_vfl": vfl_o2m + vfl_o2o,
            "loss_l1": dfl_o2m + dfl_o2o,      # logged under DFL/L1 slot for trainer telemetry compatibility
            "loss_siou": box_o2m + box_o2o,    # logged under box slot for trainer telemetry compatibility
            "loss_mask_bce": zero_mask,
            "loss_mask_dice": zero_mask,
            "loss_o2m": loss_o2m.detach(),
            "loss_o2o": loss_o2o.detach(),
            "loss_dfl": (dfl_o2m + dfl_o2o).detach(),
        }


class STVNetV3DistillLoss(nn.Module):
    """
    Teacher-Student Knowledge Distillation Loss for STVNet-Nano v3 (guided by frozen STVNet-Small v3):
      1. Base Ground-Truth DualAssign Loss (STVNetV3Loss)
      2. Channel-Wise Feature Distillation (CWD, tau=4.0) across Neck (P3, P4, P5) via train-only 1x1 adapters
         (owned by this loss module -> automatically excluded from student .stvm / .onnx exports!)
      3. Foreground-Weighted Logit & DFL Box Distribution Distillation on active anchors
    """

    requires_images: bool = True

    def __init__(
        self,
        base_loss: STVNetV3Loss,
        teacher_model: nn.Module,
        student_neck_ch: Tuple[int, int, int] = (64, 128, 192),
        teacher_neck_ch: Tuple[int, int, int] = (128, 256, 320),
        lambda_cwd: float = 1.5,
        lambda_kd_cls: float = 1.0,
        lambda_kd_dfl: float = 0.5,
        cwd_temp: float = 4.0,
        kd_temp: float = 2.0,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.lambda_cwd = float(lambda_cwd)
        self.lambda_kd_cls = float(lambda_kd_cls)
        self.lambda_kd_dfl = float(lambda_kd_dfl)
        self.cwd_temp = float(cwd_temp)
        self.kd_temp = float(kd_temp)

        # Freeze teacher completely (stored in a plain list so teacher weights are not optimized or saved)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        self._teacher_holder = [teacher_model]

        # Train-only 1x1 channel alignment projections for (P3, P4, P5)
        self.feat_adapters = nn.ModuleList([
            nn.Conv2d(sc, tc, kernel_size=1, bias=False) if sc != tc else nn.Identity()
            for sc, tc in zip(student_neck_ch, teacher_neck_ch)
        ])

    @property
    def teacher(self) -> nn.Module:
        return self._teacher_holder[0]

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self._teacher_holder[0] = self._teacher_holder[0].to(*args, **kwargs)
        return self

    def set_class_weights(self, weights: torch.Tensor) -> None:
        self.base_loss.set_class_weights(weights)

    @torch.no_grad()
    def _run_teacher(self, images: torch.Tensor) -> Dict[str, Any]:
        t_net = self.teacher
        t_net.eval()
        s1 = t_net.stem1(images)
        s2 = t_net.stage2(t_net.stem2(s1))
        s3 = t_net.stage3(s2)
        s4 = t_net.stage4(s3)
        s5 = t_net.sppf(t_net.stage5(s4))
        tp3, tp4, tp5 = t_net.neck(s3, s4, s5, s2=s2)
        t_o2o_dist, t_o2o_logits = t_net.head._run_branch([tp3, tp4, tp5], t_net.head.o2o_box, t_net.head.o2o_cls)
        res: Dict[str, Any] = {
            "neck_feats": [tp3, tp4, tp5],
            "o2o_logits": t_o2o_logits,
            "o2o_dist": t_o2o_dist,
        }
        if not getattr(t_net.head, "o2m_pruned", False) and len(t_net.head.o2m_cls) > 0:
            t_o2m_dist, t_o2m_logits = t_net.head._run_branch([tp3, tp4, tp5], t_net.head.o2m_box, t_net.head.o2m_cls)
            res["o2m_logits"] = t_o2m_logits
            res["o2m_dist"] = t_o2m_dist
        return res

    def _compute_cwd_loss(self, s_feats: List[torch.Tensor], t_feats: List[torch.Tensor]) -> torch.Tensor:
        tau = self.cwd_temp
        losses = []
        for idx, (sf, tf) in enumerate(zip(s_feats, t_feats)):
            sf_proj = self.feat_adapters[idx](sf.float()).float()
            tf_f = tf.detach().float()
            b, c, h, w = tf_f.shape
            s_log_p = F.log_softmax(sf_proj.view(b, c, h * w) / tau, dim=-1)
            t_p = F.softmax(tf_f.view(b, c, h * w) / tau, dim=-1)
            kl = F.kl_div(s_log_p, t_p, reduction="sum") * (tau * tau) / float(max(1, b * c))
            losses.append(kl)
        return sum(losses) / max(1, len(losses))

    def _compute_head_kd(
        self,
        s_logits: torch.Tensor,
        s_dist: torch.Tensor,
        t_logits: torch.Tensor,
        t_dist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_log_f = s_logits.float()
        t_log_f = t_logits.detach().float()
        t_prob = t_log_f.sigmoid()
        fg_w = t_prob.max(dim=-1).values  # [B, N]

        # Soft quality-weighted BCE logit distillation
        T = self.kd_temp
        t_soft = (t_log_f / T).sigmoid()
        bce_kd = F.binary_cross_entropy_with_logits(s_log_f / T, t_soft, reduction="none").mean(dim=-1)
        w_cls = (fg_w.clamp(min=0.02)).detach()
        loss_kd_cls = (bce_kd * w_cls).sum() / w_cls.sum().clamp(min=1.0) * (T * T)

        # Foreground DFL distribution KL distillation on confident teacher anchors (fg_w >= 0.12)
        fg_mask = fg_w >= 0.12
        if fg_mask.any():
            reg_max = self.base_loss.reg_max
            sd_fg = s_dist.float()[fg_mask].view(-1, reg_max)
            td_fg = t_dist.detach().float()[fg_mask].view(-1, reg_max)
            w_fg = fg_w[fg_mask].unsqueeze(-1).expand(-1, 4).reshape(-1).detach()
            kl_dfl = F.kl_div(F.log_softmax(sd_fg / T, dim=-1), F.softmax(td_fg / T, dim=-1), reduction="none").sum(dim=-1)
            loss_kd_dfl = (kl_dfl * w_fg).sum() / w_fg.sum().clamp(min=1.0) * (T * T)
        else:
            loss_kd_dfl = s_log_f.sum() * 0.0
        return loss_kd_cls, loss_kd_dfl

    def forward(
        self,
        outputs: Any,
        targets: List[Dict[str, torch.Tensor]],
        enable_segmentation: Optional[bool] = None,
        images: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out_dict = self.base_loss(outputs, targets, enable_segmentation=enable_segmentation)
        head_out = getattr(outputs, "dn_outputs", None)
        if images is None or head_out is None or not isinstance(head_out, dict) or "neck_feats" not in head_out:
            return out_dict

        with torch.no_grad():
            if images.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    t_out = self._run_teacher(images)
            else:
                t_out = self._run_teacher(images)

        device = images.device
        autocast_dev = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            loss_cwd = self._compute_cwd_loss(head_out["neck_feats"], t_out["neck_feats"])
            kd_cls_o2o, kd_dfl_o2o = self._compute_head_kd(
                head_out["o2o_logits"], head_out["o2o_dist"], t_out["o2o_logits"], t_out["o2o_dist"]
            )
            if "o2m_logits" in t_out and "o2m_logits" in head_out:
                kd_cls_o2m, kd_dfl_o2m = self._compute_head_kd(
                    head_out["o2m_logits"], head_out["o2m_dist"], t_out["o2m_logits"], t_out["o2m_dist"]
                )
                loss_kd_cls = 0.5 * (kd_cls_o2o + kd_cls_o2m)
                loss_kd_dfl = 0.5 * (kd_dfl_o2o + kd_dfl_o2m)
            else:
                loss_kd_cls = kd_cls_o2o
                loss_kd_dfl = kd_dfl_o2o

        kd_total = (
            self.lambda_cwd * loss_cwd
            + self.lambda_kd_cls * loss_kd_cls
            + self.lambda_kd_dfl * loss_kd_dfl
        )
        out_dict["loss_total"] = out_dict["loss_total"] + kd_total
        out_dict["loss_kd"] = kd_total.detach()
        return out_dict
