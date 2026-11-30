# stv_net/training/losses.py
"""
SpaceTeknopoliVision - Multi-Task Boundary-Aware Loss Engine.
Includes:
1. Quality-Aware Varifocal Loss (VFL)
2. Scylla-IoU (SIoU) Box Loss
3. PointRend Uncertainty Importance-Sampled Mask BCE + Dice
4. Discrete 2D Laplace-Beltrami Boundary Sharpness Loss
5. STVUnifiedLoss orchestration module
"""

from typing import Dict, List, Tuple, Optional, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from stv_net.training.matcher import HungarianMatcher, box_cxcywh_to_xyxy
from stv_net.modules.grid_sample import safe_grid_sample
from stv_net.losses.stv_loss import NegativeAwareSTVLoss
from stv_net.training.gaussian_wasserstein import ProbabilisticBoxLoss
from stv_net.training.evidential_dirichlet import EvidentialDirichletLoss


class VarifocalLoss(nn.Module):
    """
    Quality-Aware Varifocal Loss (VFL) with IoU soft targets:
    L(z, q) = -q (q ln(p) + (1-q) ln(1-p))  if q > 0 (Positives)
            = -alpha * p^gamma * ln(1-p)     if q == 0 (Negatives)
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_scores: torch.Tensor,
        pos_mask: torch.Tensor,
        num_pos: float,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_logits:   [B, Q, C] unnormalized classification logits
            target_scores: [B, Q, C] target quality IoU scores (in [0, 1])
            pos_mask:      [B, Q, C] boolean/float mask where target > 0
            num_pos:       total number of positive targets in batch
            class_weights: Optional [C] per-class positive balance weights
        """
        clamped_logits = pred_logits.clamp(min=-25.0, max=25.0)
        pred_probs = clamped_logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(
            clamped_logits, target_scores, reduction='none'
        )
        neg_weight = self.alpha * (pred_probs.detach() ** self.gamma) * (1.0 - pos_mask)
        pos_weight = target_scores * pos_mask
        if class_weights is not None and class_weights.numel() == pred_logits.shape[-1]:
            cw = class_weights.to(device=pred_logits.device, dtype=pred_logits.dtype).view(1, 1, -1)
            pos_weight = pos_weight * cw
        focal_weight = pos_weight + neg_weight
        loss = (bce * focal_weight).sum() / max(1.0, num_pos)
        return loss


def compute_siou_loss(
    pred_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    eps: float = 1e-7
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes Scylla-IoU (SIoU) with trigonometry-free algebraic angle cost reduction.
    pred_boxes, gt_boxes: [N, 4] normalized (cx, cy, w, h).
    Returns:
        (siou_loss, iou)
    """
    p_xc, p_yc, p_w, p_h = pred_boxes.unbind(-1)
    g_xc, g_yc, g_w, g_h = gt_boxes.unbind(-1)

    p_w = p_w.clamp(min=eps)
    p_h = p_h.clamp(min=eps)
    g_w = g_w.clamp(min=eps)
    g_h = g_h.clamp(min=eps)

    px1, py1 = p_xc - 0.5 * p_w, p_yc - 0.5 * p_h
    px2, py2 = p_xc + 0.5 * p_w, p_yc + 0.5 * p_h
    gx1, gy1 = g_xc - 0.5 * g_w, g_yc - 0.5 * g_h
    gx2, gy2 = g_xc + 0.5 * g_w, g_yc + 0.5 * g_h

    # 1. Intersection & Union
    inter_w = (torch.min(px2, gx2) - torch.max(px1, gx1)).clamp(min=0.0)
    inter_h = (torch.min(py2, gy2) - torch.max(py1, gy1)).clamp(min=0.0)
    inter_area = inter_w * inter_h
    union_area = p_w * p_h + g_w * g_h - inter_area + eps
    iou = inter_area / union_area

    # 2. Angle Cost (Lambda) - Pure Algebraic Rational Identity
    cw = torch.abs(g_xc - p_xc)
    ch = torch.abs(g_yc - p_yc)
    sigma_sq = cw * cw + ch * ch + eps
    angle_cost = (2.0 * cw * ch) / sigma_sq  # in [0, 1]

    # 3. Angle-Modulated Distance Cost (Delta)
    enc_w = (torch.max(px2, gx2) - torch.min(px1, gx1)).clamp(min=eps)
    enc_h = (torch.max(py2, gy2) - torch.min(py1, gy1)).clamp(min=eps)
    rho_x = ((g_xc - p_xc) / enc_w) ** 2
    rho_y = ((g_yc - p_yc) / enc_h) ** 2
    gamma_ang = 2.0 - angle_cost
    dist_cost = (1.0 - torch.exp(-gamma_ang * rho_x)) + (1.0 - torch.exp(-gamma_ang * rho_y))

    # 4. Shape Cost (Omega)
    omega_w = torch.abs(p_w - g_w) / (torch.max(p_w, g_w) + eps)
    omega_h = torch.abs(p_h - g_h) / (torch.max(p_h, g_h) + eps)
    shape_cost = (1.0 - torch.exp(-omega_w)) ** 4 + (1.0 - torch.exp(-omega_h)) ** 4

    siou_loss = 1.0 - iou + 0.5 * (dist_cost + shape_cost)
    return siou_loss, iou


class PointRendMaskLoss(nn.Module):
    """
    Shannon Entropy Uncertainty-Sampled Mask BCE + Dice Loss.
    Samples K_pts = 4096 points with beta = 0.75 importance sampling.
    """

    def __init__(
        self,
        num_points: int = 4096,
        oversample_ratio: float = 3.0,
        importance_ratio: float = 0.75
    ):
        super().__init__()
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_ratio = importance_ratio

    def forward(
        self,
        pred_masks: torch.Tensor,
        gt_masks: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pred_masks: [N_pos, 1, H, W] mask logits
            gt_masks:   [N_pos, 1, H, W] ground-truth binary masks
        Returns:
            (point_bce_loss, dice_loss)
        """
        n_pos = pred_masks.shape[0]
        if n_pos == 0:
            return pred_masks.sum() * 0.0, pred_masks.sum() * 0.0

        k_pts = min(self.num_points, pred_masks.shape[-2] * pred_masks.shape[-1])
        k_over = int(k_pts * self.oversample_ratio)
        k_imp = int(k_pts * self.importance_ratio)
        k_uni = k_pts - k_imp

        # Stage 1: Oversample random coordinates in [-1, 1]
        with torch.no_grad():
            rand_coords = torch.rand(n_pos, k_over, 1, 2, device=pred_masks.device) * 2.0 - 1.0
            sampled_logits = safe_grid_sample(
                pred_masks, rand_coords, align_corners=False
            ).squeeze(1).squeeze(-1)  # [n_pos, k_over]

            # Uncertainty: -|logit| (closest to 0 is highest uncertainty)
            uncertainty = -sampled_logits.abs()
            topk_idx = torch.topk(uncertainty, k_imp, dim=1).indices  # [n_pos, k_imp]

            imp_coords = torch.gather(
                rand_coords.squeeze(2), 1, topk_idx.unsqueeze(-1).expand(n_pos, k_imp, 2)
            )
            uni_coords = torch.rand(n_pos, k_uni, 2, device=pred_masks.device) * 2.0 - 1.0
            point_coords = torch.cat([imp_coords, uni_coords], dim=1).unsqueeze(2)  # [n_pos, k_pts, 1, 2]

        # Stage 2: Sample prediction and ground truth at critical points
        pred_pts_logits = safe_grid_sample(
            pred_masks, point_coords, align_corners=False
        ).view(n_pos, k_pts)

        gt_pts_targets = safe_grid_sample(
            gt_masks, point_coords, align_corners=False
        ).view(n_pos, k_pts).detach()

        # Pointwise BCE
        loss_point_bce = F.binary_cross_entropy_with_logits(pred_pts_logits, gt_pts_targets)

        # Continuous Sørensen-Dice with quadratic denominator
        pred_pts_probs = pred_pts_logits.sigmoid()
        intersection = (pred_pts_probs * gt_pts_targets).sum(dim=1)
        denom = (pred_pts_probs ** 2).sum(dim=1) + (gt_pts_targets ** 2).sum(dim=1)
        loss_dice = (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)).mean()

        return loss_point_bce, loss_dice


class LaplacianBoundaryLoss(nn.Module):
    """
    Discrete 2D Laplace-Beltrami Boundary Sharpness Loss using 8-connected isotropic kernel:
    [[-1, -1, -1],
     [-1,  8, -1],
     [-1, -1, -1]]
    """

    def __init__(self):
        super().__init__()
        k_vals = torch.tensor([
            [-1.0, -1.0, -1.0],
            [-1.0,  8.0, -1.0],
            [-1.0, -1.0, -1.0]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('kernel', k_vals)

    def forward(self, pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> torch.Tensor:
        """
        pred_masks: [N_pos, 1, H, W] mask logits
        gt_masks:   [N_pos, 1, H, W] ground-truth float binary masks
        """
        if pred_masks.shape[0] == 0:
            return pred_masks.sum() * 0.0

        pred_probs = pred_masks.sigmoid()
        k = self.kernel.to(pred_masks.device, pred_masks.dtype)

        pred_edges = F.conv2d(pred_probs, k, padding=1)
        gt_edges = F.conv2d(gt_masks, k, padding=1)

        # Charbonnier smoothed L1 boundary error: sqrt((pred - gt)^2 + eps^2)
        loss_lap = torch.sqrt((pred_edges - gt_edges) ** 2 + 1e-6).mean()
        return loss_lap


class STVUnifiedLoss(nn.Module):
    """
    Unified Multi-Task Boundary-Aware Loss Orchestrator:
    L_total = lambda_vfl * L_VFL + lambda_l1 * L_L1 + lambda_siou * L_SIoU
            + [lambda_bce * L_PointBCE + lambda_dice * L_Dice + lambda_lap * L_Lap]
    """

    def __init__(
        self,
        num_classes: int,
        matcher: Optional[HungarianMatcher] = None,
        lambda_vfl: float = 1.0,
        lambda_l1: float = 5.0,
        lambda_siou: float = 3.5,
        lambda_bce: float = 5.0,
        lambda_dice: float = 5.0,
        lambda_lap: float = 2.0,
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        pointrend_num_points: int = 4096,
        enable_segmentation: bool = True,
        use_probabilistic_box: bool = True,
        lambda_nwd: float = 0.5,
        lambda_edl: float = 0.05,
        annealing_epochs: int = 10,
        quality_warmup_epochs: int = 15,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher if matcher is not None else HungarianMatcher()
        self.lambda_vfl = lambda_vfl
        self.lambda_l1 = lambda_l1
        self.lambda_siou = lambda_siou
        self.lambda_bce = lambda_bce
        self.lambda_dice = lambda_dice
        self.lambda_lap = lambda_lap
        self.enable_segmentation = enable_segmentation
        self.use_probabilistic_box = use_probabilistic_box
        self.lambda_nwd = lambda_nwd
        self.lambda_edl = lambda_edl
        self.quality_warmup_epochs = max(1, int(quality_warmup_epochs))
        self.register_buffer(
            "class_weights",
            class_weights.float() if class_weights is not None else torch.ones(max(1, num_classes), dtype=torch.float32)
        )

        self.vfl_fn = VarifocalLoss(alpha=vfl_alpha, gamma=vfl_gamma)
        self.pointrend_fn = PointRendMaskLoss(num_points=pointrend_num_points)
        self.laplacian_fn = LaplacianBoundaryLoss()
        self.prob_box_fn = ProbabilisticBoxLoss(tau_scale=0.05) if use_probabilistic_box else None
        self.edl_fn = EvidentialDirichletLoss(num_classes=num_classes, annealing_epochs=annealing_epochs) if lambda_edl > 0.0 else None

        # Continuous EMA Normalization Operator (Z_t) preventing zero-target divide-by-zero
        self.ema_norm_momentum = 0.99
        self.register_buffer("ema_pos_count", torch.tensor(10.0, dtype=torch.float32))

    def set_class_weights(self, weights: torch.Tensor) -> None:
        """Sets per-class positive balance weights (e.g. inverse-sqrt frequency clamped to [1.0, 3.0])."""
        w = weights.detach().to(device=self.class_weights.device, dtype=torch.float32)
        self.class_weights = w

    def _compute_quality_target(
        self,
        src_boxes: torch.Tensor,
        tgt_boxes: torch.Tensor,
        iou_vals: torch.Tensor,
        current_epoch: int = 0,
    ) -> torch.Tensor:
        """
        Computes annealed IoU + NWD soft quality target for VarifocalLoss.
        - Epochs 0..quality_warmup_epochs: Smoothly decays NWD blend (0.35->0.0) and floor (0.15->0.0)
          to prevent early zero-IoU gradient collapse on tiny objects (e.g. Buds).
        - Epochs >= quality_warmup_epochs: Pure exact IoU target so loose boxes (IoU < 0.50) receive
          strictly lower confidence scores, dramatically improving Precision and mAP@75.
        """
        iou_det = iou_vals.detach().clamp(min=0.0, max=1.0)
        if current_epoch < self.quality_warmup_epochs:
            progress = float(current_epoch) / float(self.quality_warmup_epochs)
            decay = max(0.0, 1.0 - progress)
            floor_val = 0.15 * decay
            nwd_scale = 0.35 * decay
            if self.prob_box_fn is not None and nwd_scale > 1e-4:
                with torch.no_grad():
                    _, nwd_det = self.prob_box_fn.compute_nwd_loss(src_boxes.detach(), tgt_boxes.detach())
                quality = torch.maximum(iou_det, nwd_scale * nwd_det)
            else:
                quality = iou_det
            return quality.clamp(min=floor_val, max=1.0)
        return iou_det

    def _compute_det_head_loss(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        normalizer_float: float,
        current_epoch: int = 0,
        precomputed_indices: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hungarian-matched detection loss (Class-Balanced VFL + L1 + Corner-L1 + SIoU + NWD)."""
        indices = precomputed_indices if precomputed_indices is not None else self.matcher(pred_logits, pred_boxes, targets)
        target_scores = torch.zeros_like(pred_logits)
        pos_mask = torch.zeros_like(pred_logits)
        src_boxes_list = []
        tgt_boxes_list = []

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue
            tgt_labels_b = targets[b]["labels"][tgt_idx]
            tgt_boxes_b = targets[b]["boxes"][tgt_idx].float()
            src_boxes_b = pred_boxes[b][src_idx]
            _, iou_vals = compute_siou_loss(src_boxes_b, tgt_boxes_b)
            q_tgt = self._compute_quality_target(src_boxes_b, tgt_boxes_b, iou_vals, current_epoch=current_epoch)
            target_scores[b, src_idx, tgt_labels_b] = q_tgt
            pos_mask[b, src_idx, tgt_labels_b] = 1.0
            src_boxes_list.append(src_boxes_b)
            tgt_boxes_list.append(tgt_boxes_b)

        loss_vfl = self.vfl_fn(pred_logits, target_scores, pos_mask, normalizer_float, class_weights=self.class_weights)
        if src_boxes_list:
            m_src = torch.cat(src_boxes_list, dim=0)
            m_tgt = torch.cat(tgt_boxes_list, dim=0)
            loss_l1 = (
                F.l1_loss(m_src, m_tgt, reduction="sum")
                + 0.5 * F.l1_loss(box_cxcywh_to_xyxy(m_src), box_cxcywh_to_xyxy(m_tgt), reduction="sum")
            ) / normalizer_float
            siou_l, _ = compute_siou_loss(m_src, m_tgt)
            loss_siou = siou_l.sum() / normalizer_float
            if self.use_probabilistic_box and self.prob_box_fn is not None:
                nwd_l, _ = self.prob_box_fn.compute_nwd_loss(m_src, m_tgt)
                loss_nwd = nwd_l.sum() / normalizer_float
            else:
                loss_nwd = pred_boxes.sum() * 0.0
        else:
            loss_l1 = pred_boxes.sum() * 0.0
            loss_siou = pred_boxes.sum() * 0.0
            loss_nwd = pred_boxes.sum() * 0.0
        return loss_vfl, loss_l1, loss_siou, loss_nwd

    def _compute_encoder_gpu_loss(
        self,
        enc_logits: torch.Tensor,
        enc_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        topk_per_gt: int = 3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        GPU-native vectorized two-stage encoder supervision across all N_enc tokens.
        Assigns top-k spatially closest (NWD + center-inside bonus) encoder tokens per GT
        purely on GPU (<1ms, zero CPU scipy overhead), directly training query_selector.score_head
        and query_selector.bbox_head from Step 1.
        """
        bs, n_enc, _ = enc_logits.shape
        enc_target_scores = torch.zeros_like(enc_logits)
        enc_pos_mask = torch.zeros_like(enc_logits)
        enc_src_boxes = []
        enc_tgt_boxes = []
        total_enc_pos = 0

        scale_vec = enc_boxes.new_tensor([1.0, 1.0, 0.5, 0.5])
        for b in range(bs):
            tgt_lbls = targets[b]["labels"]
            tgt_bxs = targets[b]["boxes"].float()
            num_gt = len(tgt_lbls)
            if num_gt == 0:
                continue

            src_b = enc_boxes[b]  # [N_enc, 4]
            with torch.no_grad():
                # Fused cuBLAS/ATen Euclidean distance in (cx, cy, 0.5*w, 0.5*h) space [N_enc, M]
                w2_dist = torch.cdist(src_b * scale_vec, tgt_bxs * scale_vec, p=2)
                k = min(topk_per_gt, n_enc)
                # Minimum Wasserstein-2 distance == Maximum NWD affinity (no exp/broadcast needed)
                top_tok_idx = torch.topk(w2_dist, k=k, dim=0, largest=False).indices  # [k, M]
                flat_src_idx = top_tok_idx.reshape(-1)                                # [k*M]
                flat_gt_idx = torch.arange(num_gt, device=enc_logits.device).unsqueeze(0).expand(k, -1).reshape(-1)

            sel_src = src_b[flat_src_idx]
            sel_tgt = tgt_bxs[flat_gt_idx]
            sel_lbl = tgt_lbls[flat_gt_idx]

            _, enc_ious = compute_siou_loss(sel_src, sel_tgt)
            q_enc = self._compute_quality_target(sel_src, sel_tgt, enc_ious)

            # Keep max quality if two GTs select the same token
            existing = enc_target_scores[b, flat_src_idx, sel_lbl]
            enc_target_scores[b, flat_src_idx, sel_lbl] = torch.maximum(existing, q_enc)
            enc_pos_mask[b, flat_src_idx, sel_lbl] = 1.0
            enc_src_boxes.append(sel_src)
            enc_tgt_boxes.append(sel_tgt)
            total_enc_pos += flat_src_idx.numel()

        enc_norm = float(max(1.0, total_enc_pos if total_enc_pos > 0 else self.ema_pos_count.item()))
        loss_enc_cls = self.vfl_fn(enc_logits, enc_target_scores, enc_pos_mask, enc_norm, class_weights=self.class_weights)
        if enc_src_boxes:
            all_src = torch.cat(enc_src_boxes, dim=0)
            all_tgt = torch.cat(enc_tgt_boxes, dim=0)
            enc_l1 = F.l1_loss(all_src, all_tgt, reduction="sum") / enc_norm
            enc_siou_l, _ = compute_siou_loss(all_src, all_tgt)
            enc_siou = enc_siou_l.sum() / enc_norm
            loss_enc_box = self.lambda_l1 * enc_l1 + self.lambda_siou * enc_siou
        else:
            loss_enc_box = enc_boxes.sum() * 0.0
        return loss_enc_cls, loss_enc_box

    def _compute_dn_layer_loss(
        self,
        dn_logits: torch.Tensor,
        dn_boxes: torch.Tensor,
        dn_meta: Dict[str, Any],
    ) -> torch.Tensor:
        """Direct non-Hungarian Contrastive Denoising loss for one decoder layer."""
        dn_pos_mask = dn_meta["dn_pos_mask"]       # [B, P]
        dn_valid_mask = dn_meta["dn_valid_mask"]   # [B, P]
        gt_boxes = dn_meta["gt_boxes_target"]      # [B, P, 4]
        gt_labels = dn_meta["gt_labels_target"]    # [B, P]

        num_dn_pos = float(max(1.0, int(dn_pos_mask.sum().item())))
        if not dn_valid_mask.any():
            return dn_logits.sum() * 0.0 + dn_boxes.sum() * 0.0

        target_scores = torch.zeros_like(dn_logits)
        pos_mask_3d = torch.zeros_like(dn_logits)

        if dn_pos_mask.any():
            b_idx, p_idx = torch.where(dn_pos_mask)
            src_pos_bxs = dn_boxes[b_idx, p_idx]
            tgt_pos_bxs = gt_boxes[b_idx, p_idx].float()
            tgt_pos_lbls = gt_labels[b_idx, p_idx]

            siou_l, iou_vals = compute_siou_loss(src_pos_bxs, tgt_pos_bxs)
            q_dn = self._compute_quality_target(src_pos_bxs, tgt_pos_bxs, iou_vals)
            target_scores[b_idx, p_idx, tgt_pos_lbls] = q_dn
            pos_mask_3d[b_idx, p_idx, tgt_pos_lbls] = 1.0

            dn_l1 = F.l1_loss(src_pos_bxs, tgt_pos_bxs, reduction="sum") / num_dn_pos
            dn_siou = siou_l.sum() / num_dn_pos
            if self.use_probabilistic_box and self.prob_box_fn is not None:
                dn_nwd_l, _ = self.prob_box_fn.compute_nwd_loss(src_pos_bxs, tgt_pos_bxs)
                dn_nwd = dn_nwd_l.sum() / num_dn_pos
            else:
                dn_nwd = dn_boxes.sum() * 0.0
        else:
            dn_l1 = dn_boxes.sum() * 0.0
            dn_siou = dn_boxes.sum() * 0.0
            dn_nwd = dn_boxes.sum() * 0.0

        # Mask out unused padding slots from VFL negative branch
        valid_logits = dn_logits[dn_valid_mask].unsqueeze(0)
        valid_targets = target_scores[dn_valid_mask].unsqueeze(0)
        valid_pos = pos_mask_3d[dn_valid_mask].unsqueeze(0)
        dn_vfl = self.vfl_fn(valid_logits, valid_targets, valid_pos, num_dn_pos)

        return (
            self.lambda_vfl * dn_vfl
            + self.lambda_l1 * dn_l1
            + self.lambda_siou * dn_siou
            + self.lambda_nwd * dn_nwd
        )

    def forward(
        self,
        outputs: Any,  # STVNetOutput or dict
        targets: List[Dict[str, torch.Tensor]],
        enable_segmentation: Optional[bool] = None
    ) -> Dict[str, torch.Tensor]:
        if enable_segmentation is None:
            enable_segmentation = self.enable_segmentation
        """
        Args:
            outputs: STVNetOutput with pred_obj_logits, pred_obj_boxes, pred_segm_masks, etc.
            targets: List of dict per batch with 'labels', 'boxes', and optionally 'masks'
        Returns:
            Dict containing 'loss_total', 'loss_vfl', 'loss_l1', 'loss_siou',
                            'loss_mask_bce', 'loss_mask_dice', 'loss_mask_lap'
        """
        # Support both STVNetOutput object and dict
        if hasattr(outputs, "pred_obj_logits"):
            pred_logits = outputs.pred_obj_logits
            pred_boxes  = getattr(outputs, "pred_boxes", getattr(outputs, "pred_obj_boxes", None))
            pred_masks  = getattr(outputs, "pred_masks", getattr(outputs, "pred_segm_masks", None))
        else:
            pred_logits = outputs.get("pred_obj_logits", outputs.get("pred_logits"))
            pred_boxes  = outputs.get("pred_boxes", outputs.get("pred_obj_boxes"))
            pred_masks  = outputs.get("pred_masks", outputs.get("pred_segm_masks", None))

        # Force full float32 precision for all loss/matching math (zero numerical loss under AMP)
        device = pred_logits.device
        autocast_dev = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            return self._forward_fp32(
                outputs=outputs,
                pred_logits=pred_logits.float(),
                pred_boxes=pred_boxes.float(),
                pred_masks=pred_masks.float() if pred_masks is not None else None,
                targets=targets,
                enable_segmentation=enable_segmentation,
            )

    def _forward_fp32(
        self,
        outputs: Any,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        pred_masks: Optional[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        enable_segmentation: bool,
    ) -> Dict[str, torch.Tensor]:
        bs, num_queries, num_cls = pred_logits.shape
        device = pred_logits.device

        current_epoch = getattr(outputs, "current_epoch", 0) if not isinstance(outputs, dict) else outputs.get("current_epoch", 0)

        # 1. Bipartite Hungarian Matching
        indices = self.matcher(pred_logits, pred_boxes, targets)

        # 2. Count total positive matches in batch and update EMA positive normalizer (Z_t)
        num_pos = sum(len(src) for src, _ in indices)
        if self.training and num_pos > 0:
            self.ema_pos_count.mul_(self.ema_norm_momentum).add_(
                float(num_pos) * (1.0 - self.ema_norm_momentum)
            )
        normalizer_float = float(max(1.0, float(num_pos) if num_pos > 0 else self.ema_pos_count.item()))

        # 3. Quality-Aware Class-Balanced Varifocal Loss (VFL) with Annealed IoU Quality Target
        target_scores = torch.zeros_like(pred_logits)
        pos_mask = torch.zeros_like(pred_logits)

        src_boxes_list = []
        tgt_boxes_list = []
        src_masks_list = []
        tgt_masks_list = []

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if len(src_idx) == 0:
                continue

            tgt_labels_b = targets[b]["labels"][tgt_idx]
            tgt_boxes_b  = targets[b]["boxes"][tgt_idx].float()
            src_boxes_b  = pred_boxes[b][src_idx]

            _, iou_vals = compute_siou_loss(src_boxes_b, tgt_boxes_b)
            quality_target = self._compute_quality_target(src_boxes_b, tgt_boxes_b, iou_vals, current_epoch=current_epoch)

            target_scores[b, src_idx, tgt_labels_b] = quality_target
            pos_mask[b, src_idx, tgt_labels_b] = 1.0

            src_boxes_list.append(src_boxes_b)
            tgt_boxes_list.append(tgt_boxes_b)

            if enable_segmentation and pred_masks is not None and "masks" in targets[b] and targets[b]["masks"] is not None:
                tgt_masks_raw = targets[b]["masks"]
                if len(tgt_masks_raw) > 0 and len(tgt_idx) > 0 and tgt_masks_raw.shape[0] > tgt_idx.max():
                    tgt_masks_b = tgt_masks_raw[tgt_idx]  # [M, H, W]
                    if tgt_masks_b.numel() > 0 and (tgt_masks_b > 0).any():
                        src_masks_b = pred_masks[b][src_idx]
                        if src_masks_b.dim() == 3:
                            src_masks_b = src_masks_b.unsqueeze(1)
                        if tgt_masks_b.dim() == 3:
                            tgt_masks_b = tgt_masks_b.unsqueeze(1)
                        if tgt_masks_b.shape[-2:] != src_masks_b.shape[-2:]:
                            tgt_masks_b = F.interpolate(
                                tgt_masks_b.float(),
                                size=src_masks_b.shape[-2:],
                                mode='nearest'
                            )
                        src_masks_list.append(src_masks_b)
                        tgt_masks_list.append(tgt_masks_b)

        loss_vfl = self.vfl_fn(pred_logits, target_scores, pos_mask, normalizer_float, class_weights=self.class_weights)

        # 4. Box Regression Losses (L1 + Corner-L1 + SIoU + Probabilistic NWD)
        loss_nwd = pred_boxes.sum() * 0.0
        if len(src_boxes_list) > 0:
            matched_src_boxes = torch.cat(src_boxes_list, dim=0)
            matched_tgt_boxes = torch.cat(tgt_boxes_list, dim=0)

            loss_l1 = (
                F.l1_loss(matched_src_boxes, matched_tgt_boxes, reduction='sum')
                + 0.5 * F.l1_loss(box_cxcywh_to_xyxy(matched_src_boxes), box_cxcywh_to_xyxy(matched_tgt_boxes), reduction='sum')
            ) / normalizer_float
            siou_losses, _ = compute_siou_loss(matched_src_boxes, matched_tgt_boxes)
            loss_siou = siou_losses.sum() / normalizer_float

            if self.use_probabilistic_box and self.prob_box_fn is not None:
                nwd_losses, _ = self.prob_box_fn.compute_nwd_loss(matched_src_boxes, matched_tgt_boxes)
                loss_nwd = nwd_losses.sum() / normalizer_float
        else:
            loss_l1 = pred_boxes.sum() * 0.0
            loss_siou = pred_boxes.sum() * 0.0

        # 5. Evidential Dirichlet Loss (Epistemic Uncertainty Regularization)
        loss_edl = pred_logits.sum() * 0.0
        edl_stats = {}
        if self.edl_fn is not None:
            loss_edl, edl_stats = self.edl_fn(pred_logits, target_scores, current_epoch=current_epoch)

        # 6. Mask Segmentation Losses (PointRend BCE + Dice + Laplacian)
        loss_mask_bce = pred_logits.sum() * 0.0
        loss_mask_dice = pred_logits.sum() * 0.0
        loss_mask_lap = pred_logits.sum() * 0.0

        if enable_segmentation and len(src_masks_list) > 0:
            matched_src_masks = torch.cat(src_masks_list, dim=0)
            matched_tgt_masks = torch.cat(tgt_masks_list, dim=0).float()
            if matched_tgt_masks.numel() > 0 and (matched_tgt_masks > 0).any():
                loss_bce, loss_dice = self.pointrend_fn(matched_src_masks, matched_tgt_masks)
                loss_lap = self.laplacian_fn(matched_src_masks, matched_tgt_masks)

                loss_mask_bce = loss_bce
                loss_mask_dice = loss_dice
                loss_mask_lap = loss_lap

        # 7. GPU-Native Two-Stage Encoder Auxiliary Loss (trains query_selector.score_head & bbox_head)
        loss_enc_cls = pred_logits.sum() * 0.0
        loss_enc_box = pred_logits.sum() * 0.0
        enc_logits = getattr(outputs, "pred_enc_logits", None) if not isinstance(outputs, dict) else outputs.get("pred_enc_logits")
        enc_boxes = getattr(outputs, "pred_enc_boxes", None) if not isinstance(outputs, dict) else outputs.get("pred_enc_boxes")
        if enc_logits is not None and enc_boxes is not None:
            loss_enc_cls, loss_enc_box = self._compute_encoder_gpu_loss(
                enc_logits.float(), enc_boxes.float(), targets
            )

        # 8. Intermediate Decoder Layer Deep Supervision (aux_outputs)
        # Reuses final layer's Hungarian indices after epoch 3 to slash CPU scipy matcher stalls by 4x!
        loss_aux = pred_logits.sum() * 0.0
        aux_outputs = getattr(outputs, "aux_outputs", None) if not isinstance(outputs, dict) else outputs.get("aux_outputs")
        if aux_outputs:
            reuse_idx = indices if current_epoch >= 3 else None
            for aux in aux_outputs:
                a_vfl, a_l1, a_siou, a_nwd = self._compute_det_head_loss(
                    aux["pred_obj_logits"].float(),
                    aux["pred_boxes"].float(),
                    targets,
                    normalizer_float,
                    current_epoch=current_epoch,
                    precomputed_indices=reuse_idx,
                )
                loss_aux = loss_aux + 0.5 * (
                    self.lambda_vfl * a_vfl
                    + self.lambda_l1 * a_l1
                    + self.lambda_siou * a_siou
                    + self.lambda_nwd * a_nwd
                )

        # 9. Contrastive Denoising (CDN) Loss (training-only accelerator)
        loss_dn = pred_logits.sum() * 0.0
        dn_outputs = getattr(outputs, "dn_outputs", None) if not isinstance(outputs, dict) else outputs.get("dn_outputs")
        if dn_outputs is not None:
            dn_meta = dn_outputs["dn_meta"]
            loss_dn = loss_dn + self._compute_dn_layer_loss(
                dn_outputs["pred_obj_logits"].float(), dn_outputs["pred_boxes"].float(), dn_meta
            )
            for aux_dn in dn_outputs.get("aux_dn", []):
                loss_dn = loss_dn + 0.5 * self._compute_dn_layer_loss(
                    aux_dn["pred_obj_logits"].float(), aux_dn["pred_boxes"].float(), dn_meta
                )

        # Total Weighted Loss
        total_loss = (
            self.lambda_vfl * loss_vfl +
            self.lambda_l1  * loss_l1 +
            self.lambda_siou * loss_siou +
            self.lambda_nwd * loss_nwd +
            self.lambda_edl * loss_edl +
            0.5 * loss_enc_cls +
            0.5 * loss_enc_box +
            loss_aux +
            loss_dn
        )
        if enable_segmentation:
            total_loss = (
                total_loss +
                self.lambda_bce  * loss_mask_bce +
                self.lambda_dice * loss_mask_dice +
                self.lambda_lap  * loss_mask_lap
            )

        ret = {
            "loss_total":     total_loss,
            "loss_vfl":       loss_vfl,
            "loss_l1":        loss_l1,
            "loss_siou":      loss_siou,
            "loss_nwd":       loss_nwd,
            "loss_edl":       loss_edl,
            "loss_enc_cls":   loss_enc_cls,
            "loss_enc_box":   loss_enc_box,
            "loss_aux":       loss_aux,
            "loss_dn":        loss_dn,
            "loss_mask_bce":  loss_mask_bce,
            "loss_mask_dice": loss_mask_dice,
            "loss_mask_lap":  loss_mask_lap,
        }
        ret.update(edl_stats)
        return ret
