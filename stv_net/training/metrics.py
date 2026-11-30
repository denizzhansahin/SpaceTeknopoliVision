# stv_net/training/metrics.py
"""
SpaceTeknopoliVision - Evaluation Metrics Engine.
Computes comprehensive object detection and instance segmentation metrics:
- Precision (P), Recall (R), F1 Score
- Mean Average Precision (mAP@0.50, mAP@0.75, mAP@0.50:0.95) for Bounding Boxes
- Mean Average Precision (mAP@0.50, mAP@0.75, mAP@0.50:0.95) for Polygons / Masks
- Composite Fitness Metric
Zero external library dependencies (pure PyTorch & NumPy).
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional, Any
import torch
import numpy as np


def compute_detection_ece(
    scores: np.ndarray,
    is_tp: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Computes Expected Calibration Error (ECE) for object detection predictions.
    Measures how closely predicted confidence scores match actual empirical precision
    across n_bins confidence intervals in [0, 1]. Target: ECE < 0.05.
    """
    scores = np.asarray(scores, dtype=np.float64)
    is_tp = np.asarray(is_tp, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (scores >= lo) & (scores <= hi if i == n_bins - 1 else scores < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(scores[mask].mean())
            avg_acc = float(is_tp[mask].mean())
            ece += (cnt / float(n)) * abs(avg_acc - avg_conf)
    return float(ece)


def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Computes pairwise IoU between two sets of boxes [N, 4] and [M, 4] in (x1, y1, x2, y2).
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=boxes1.dtype, device=boxes1.device)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter

    return inter / union.clamp(min=1e-6)


def mask_iou(masks1: torch.Tensor, masks2: torch.Tensor) -> torch.Tensor:
    """
    Computes pairwise IoU between two sets of binary masks [N, H1, W1] and [M, H2, W2].
    """
    if masks1.numel() == 0 or masks2.numel() == 0:
        return torch.zeros((masks1.shape[0], masks2.shape[0]), dtype=torch.float32, device=masks1.device)

    m1 = masks1.float()
    m2 = masks2.float()

    if m1.ndim == 2:
        m1 = m1.unsqueeze(0)
    if m2.ndim == 2:
        m2 = m2.unsqueeze(0)

    # Resample masks2 if resolution differs from masks1
    if m1.shape[-2:] != m2.shape[-2:]:
        import torch.nn.functional as F
        m2 = F.interpolate(m2.unsqueeze(1), size=m1.shape[-2:], mode="nearest").squeeze(1)

    m1_flat = m1.view(m1.shape[0], -1)
    m2_flat = m2.view(m2.shape[0], -1)

    inter = torch.mm(m1_flat, m2_flat.t())
    area1 = m1_flat.sum(dim=1, keepdim=True)
    area2 = m2_flat.sum(dim=1, keepdim=True).t()
    union = area1 + area2 - inter

    return inter / union.clamp(min=1e-6)


def box_iou_numpy(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Pure NumPy pairwise IoU between [N, 4] and [M, 4] boxes in (x1, y1, x2, y2).
    Used by MetricEvaluator: computing IoU on MPS broadcast views leaks memory
    when interleaved with training, while CPU-side NumPy matching is leak-free
    and the tensors involved are tiny (<= a few hundred boxes).
    """
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float32)

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0.0, None) * np.clip(boxes1[:, 3] - boxes1[:, 1], 0.0, None)
    area2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0.0, None) * np.clip(boxes2[:, 3] - boxes2[:, 1], 0.0, None)
    union = area1[:, None] + area2[None, :] - inter

    return (inter / np.clip(union, 1e-6, None)).astype(np.float32)


def mask_iou_numpy(masks1: np.ndarray, masks2: np.ndarray) -> np.ndarray:
    """Pure NumPy pairwise mask IoU between [N, H1, W1] and [M, H2, W2] binary masks."""
    if masks1.shape[0] == 0 or masks2.shape[0] == 0:
        return np.zeros((masks1.shape[0], masks2.shape[0]), dtype=np.float32)

    if masks1.ndim == 2:
        masks1 = masks1[None]
    if masks2.ndim == 2:
        masks2 = masks2[None]

    m1 = masks1.astype(np.float32).reshape(masks1.shape[0], -1)
    m2 = masks2.astype(np.float32).reshape(masks2.shape[0], -1)

    inter = m1 @ m2.T
    area1 = m1.sum(axis=1, keepdims=True)
    area2 = m2.sum(axis=1, keepdims=True).T
    union = area1 + area2 - inter

    return (inter / np.clip(union, 1e-6, None)).astype(np.float32)


def compute_ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    """
    Computes Average Precision (AP) using the continuous area under the PR curve.
    """
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))

    # Compute maximum precision for recall >= r
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # Find points where recall changes
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


class MetricEvaluator:
    """
    Accumulates detection & segmentation predictions and ground truth,
    and calculates mAP@0.50, mAP@0.50:0.95, Precision, Recall, and Fitness.
    """

    def __init__(self, iou_thresholds: Optional[List[float]] = None):
        if iou_thresholds is None:
            # COCO 10 IoU thresholds from 0.50 to 0.95 with step 0.05
            self.iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
        else:
            self.iou_thresholds = iou_thresholds

        self.reset()

    def reset(self):
        self.stats_box = []   # (correct_matrix, scores, pred_labels, gt_labels)
        self.stats_mask = []
        self.bg_false_positives = 0
        self.bg_negative_images = 0

    def update(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        pred_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        pred_masks: Optional[torch.Tensor] = None,
        gt_masks: Optional[torch.Tensor] = None,
    ):
        """
        Updates batch predictions against ground truth.

        Matching runs entirely on CPU/NumPy after ONE device->CPU transfer per
        image. The previous implementation indexed MPS tensors element-by-element
        inside nested Python loops (~30k syncs per validation epoch), which leaked
        ~90 MB of C-heap memory per epoch on Apple Silicon and was also very slow.
        """
        num_preds = len(pred_boxes)
        num_gts = len(gt_boxes)

        if num_preds == 0:
            if num_gts == 0:
                self.bg_negative_images += 1
            else:
                self.stats_box.append((
                    np.zeros((0, len(self.iou_thresholds)), dtype=bool),
                    np.empty(0, dtype=np.float32),
                    np.empty(0, dtype=np.int64),
                    gt_labels.detach().cpu().numpy()
                ))
            return

        if num_gts == 0:
            self.bg_negative_images += 1
            scores_np = pred_scores.detach().cpu().numpy()
            self.bg_false_positives += int(np.count_nonzero(scores_np >= 0.25))
            self.stats_box.append((
                np.zeros((num_preds, len(self.iou_thresholds)), dtype=bool),
                scores_np,
                pred_labels.detach().cpu().numpy(),
                np.empty(0, dtype=np.int64)
            ))
            return

        # One-time CPU transfer (single sync per image instead of ~Q*M*T syncs).
        # IoU matching is computed in NumPy: doing it with MPS broadcast ops on
        # advanced-indexed views leaks ~4 MB of C-heap per validation image when
        # alternating with training epochs (observed on Apple Silicon).
        scores_np = pred_scores.detach().cpu().numpy()
        labels_np = pred_labels.detach().cpu().numpy()
        gt_labels_np = gt_labels.detach().cpu().numpy()

        # 1. Bounding Box Matching
        ious_np = box_iou_numpy(pred_boxes.detach().cpu().numpy(), gt_boxes.detach().cpu().numpy())
        correct_box = np.zeros((num_preds, len(self.iou_thresholds)), dtype=bool)

        for i, iou_th in enumerate(self.iou_thresholds):
            # Match each prediction to highest IoU ground truth of same class
            matched_gt = set()
            order = np.argsort(-scores_np)

            for p_idx in order:
                p_idx = int(p_idx)
                p_cls = labels_np[p_idx]
                best_iou = -1.0
                best_g = -1

                for g_idx in range(num_gts):
                    if g_idx in matched_gt or gt_labels_np[g_idx] != p_cls:
                        continue
                    curr_iou = ious_np[p_idx, g_idx]
                    if curr_iou >= iou_th and curr_iou > best_iou:
                        best_iou = curr_iou
                        best_g = g_idx

                if best_g >= 0:
                    correct_box[p_idx, i] = True
                    matched_gt.add(best_g)

        self.stats_box.append((
            correct_box,
            scores_np,
            labels_np,
            gt_labels_np
        ))

        # 2. Mask Matching (if masks present)
        if pred_masks is not None and gt_masks is not None and len(pred_masks) > 0 and len(gt_masks) > 0:
            mask_ious_np = mask_iou_numpy(
                (pred_masks > 0).detach().cpu().numpy(),
                (gt_masks > 0).detach().cpu().numpy()
            )
            correct_mask = np.zeros((num_preds, len(self.iou_thresholds)), dtype=bool)

            for i, iou_th in enumerate(self.iou_thresholds):
                matched_gt_m = set()
                order = np.argsort(-scores_np)

                for p_idx in order:
                    p_idx = int(p_idx)
                    p_cls = labels_np[p_idx]
                    best_iou_m = -1.0
                    best_gm = -1

                    for g_idx in range(num_gts):
                        if g_idx in matched_gt_m or gt_labels_np[g_idx] != p_cls:
                            continue
                        if p_idx < mask_ious_np.shape[0] and g_idx < mask_ious_np.shape[1]:
                            curr_m_iou = mask_ious_np[p_idx, g_idx]
                            if curr_m_iou >= iou_th and curr_m_iou > best_iou_m:
                                best_iou_m = curr_m_iou
                                best_gm = g_idx

                    if best_gm >= 0:
                        correct_mask[p_idx, i] = True
                        matched_gt_m.add(best_gm)

            self.stats_mask.append((
                correct_mask,
                scores_np,
                labels_np,
                gt_labels_np
            ))

    def compute(self) -> Dict[str, float]:
        """
        Computes summary metrics across all accumulated batches.
        """
        box_metrics = self._compute_stats(self.stats_box)
        mask_metrics = self._compute_stats(self.stats_mask) if self.stats_mask else {
            "mAP50": 0.0, "mAP75": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0
        }

        # Combined multi-task fitness: 0.1 * mAP50 + 0.9 * mAP50_95
        fitness = 0.1 * box_metrics["mAP50"] + 0.9 * box_metrics["mAP50_95"]

        return {
            "precision": box_metrics["precision"],
            "recall": box_metrics["recall"],
            "f1": box_metrics["f1"],
            "mAP50": box_metrics["mAP50"],
            "mAP75": box_metrics["mAP75"],
            "mAP50_95": box_metrics["mAP50_95"],
            "mAP50_mask": mask_metrics["mAP50"],
            "mAP75_mask": mask_metrics["mAP75"],
            "mAP50_95_mask": mask_metrics["mAP50_95"],
            "fitness": fitness,
            "bg_false_positives": float(self.bg_false_positives),
            "val/bg_false_positives": float(self.bg_false_positives),
            "bg_negative_images": float(self.bg_negative_images),
        }

    def _compute_stats(self, stats: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Dict[str, float]:
        if not stats:
            return {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "mAP50": 0.0, "mAP75": 0.0, "mAP50_95": 0.0
            }

        correct_all = np.concatenate([s[0] for s in stats], axis=0) if stats else np.empty((0, len(self.iou_thresholds)), dtype=bool)
        scores_all = np.concatenate([s[1] for s in stats], axis=0) if stats else np.empty(0, dtype=np.float32)
        pred_labels_all = np.concatenate([s[2] for s in stats], axis=0) if stats else np.empty(0, dtype=np.int64)
        gt_labels_all = np.concatenate([s[3] for s in stats], axis=0) if stats else np.empty(0, dtype=np.int64)

        num_gts = len(gt_labels_all)
        if num_gts == 0:
            return {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "mAP50": 0.0, "mAP75": 0.0, "mAP50_95": 0.0
            }

        if len(scores_all) == 0:
            return {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "mAP50": 0.0, "mAP75": 0.0, "mAP50_95": 0.0
            }

        # Unique classes
        classes = np.unique(np.concatenate((pred_labels_all, gt_labels_all)))
        ap_matrix = np.zeros((len(classes), len(self.iou_thresholds)))
        p_list, r_list = [], []

        for c_idx, c in enumerate(classes):
            c_pred_mask = (pred_labels_all == c)
            c_num_gt = np.sum(gt_labels_all == c)

            if c_num_gt == 0:
                continue

            if np.sum(c_pred_mask) == 0:
                p_list.append(0.0)
                r_list.append(0.0)
                continue

            c_scores = scores_all[c_pred_mask]
            c_correct = correct_all[c_pred_mask]
            sort_order = np.argsort(-c_scores)

            c_correct = c_correct[sort_order]

            # Compute precision & recall curves for each IoU threshold
            for t_idx in range(len(self.iou_thresholds)):
                tp = np.cumsum(c_correct[:, t_idx])
                fp = np.cumsum(~c_correct[:, t_idx])
                rec = tp / max(1, c_num_gt)
                prec = tp / (tp + fp + 1e-16)

                ap_matrix[c_idx, t_idx] = compute_ap_from_pr(rec, prec)
                if t_idx == 0:  # IoU 0.50
                    p_list.append(float(prec[-1]) if len(prec) else 0.0)
                    r_list.append(float(rec[-1]) if len(rec) else 0.0)

        mean_p = float(np.mean(p_list)) if p_list else 0.0
        mean_r = float(np.mean(r_list)) if r_list else 0.0
        f1 = float(2 * mean_p * mean_r / (mean_p + mean_r + 1e-16))

        map50 = float(np.mean(ap_matrix[:, 0])) if ap_matrix.shape[0] else 0.0
        map75 = float(np.mean(ap_matrix[:, 5])) if ap_matrix.shape[0] and ap_matrix.shape[1] > 5 else 0.0
        map50_95 = float(np.mean(ap_matrix)) if ap_matrix.size else 0.0

        # F1 @ conf=0.50 & Expected Calibration Error (ECE, 10-bin) for Benchmark-3 standard
        f1_c50 = 0.0
        ece_val = 0.0
        if len(scores_all) > 0 and len(correct_all) > 0:
            tp50_flags = correct_all[:, 0].astype(np.float64)
            m50 = scores_all >= 0.50
            tp_50 = float(tp50_flags[m50].sum())
            fp_50 = float((~correct_all[m50, 0]).sum())
            tot_gt = max(1, len(gt_labels_all))
            p50 = tp_50 / max(1.0, tp_50 + fp_50)
            r50 = tp_50 / float(tot_gt)
            f1_c50 = float(2.0 * p50 * r50 / (p50 + r50 + 1e-16))
            ece_val = compute_detection_ece(scores_all, tp50_flags, n_bins=10)

        return {
            "precision": mean_p,
            "recall": mean_r,
            "f1": f1,
            "f1_c50": f1_c50,
            "ece": ece_val,
            "mAP50": map50,
            "mAP75": map75,
            "mAP50_95": map50_95,
        }

    def compute_confusion_matrix(self, num_classes: int) -> np.ndarray:
        """
        Computes (num_classes + 1) x (num_classes + 1) confusion matrix where
        index `num_classes` represents Background (FP / FN).
        """
        K = max(1, int(num_classes))
        matrix = np.zeros((K + 1, K + 1), dtype=np.int32)
        bg_idx = K

        for (correct_box, scores, pred_labels, gt_labels) in self.stats_box:
            num_preds = len(scores)
            num_gts = len(gt_labels)

            matched_preds = set()
            if num_preds > 0 and len(correct_box) > 0:
                is_correct_50 = correct_box[:, 0]  # IoU 0.50 threshold
                for p_idx in range(num_preds):
                    if scores[p_idx] < 0.25:
                        continue
                    p_cls = int(pred_labels[p_idx])
                    if p_cls < 0 or p_cls >= K:
                        continue
                    if is_correct_50[p_idx]:
                        matrix[p_cls, p_cls] += 1
                        matched_preds.add(p_idx)
                    else:
                        matrix[bg_idx, p_cls] += 1  # False positive

            # Ground truths not matched are false negatives
            num_matched_tps = len(matched_preds)
            if num_gts > num_matched_tps:
                # Count unmatched GTs
                for g_cls in gt_labels:
                    g_c = int(g_cls)
                    if 0 <= g_c < K:
                        matrix[g_c, bg_idx] += 1

        return matrix

    def compute_pr_curves_per_class(self, num_classes: int) -> Dict[int, Dict[str, Any]]:
        """
        Extracts interpolated Precision-Recall curves and AP50 for each class.
        """
        if not self.stats_box:
            return {}

        correct_all = np.concatenate([s[0] for s in self.stats_box], axis=0) if self.stats_box else np.empty((0, len(self.iou_thresholds)), dtype=bool)
        scores_all = np.concatenate([s[1] for s in self.stats_box], axis=0) if self.stats_box else np.empty(0, dtype=np.float32)
        pred_labels_all = np.concatenate([s[2] for s in self.stats_box], axis=0) if self.stats_box else np.empty(0, dtype=np.int64)
        gt_labels_all = np.concatenate([s[3] for s in self.stats_box], axis=0) if self.stats_box else np.empty(0, dtype=np.int64)

        curves = {}
        for c in range(max(1, num_classes)):
            c_pred_mask = (pred_labels_all == c)
            c_num_gt = np.sum(gt_labels_all == c)

            if c_num_gt == 0:
                continue

            if np.sum(c_pred_mask) == 0:
                curves[c] = {
                    "recall": np.array([0.0, 1.0]),
                    "precision": np.array([0.0, 0.0]),
                    "ap50": 0.0,
                    "num_gt": int(c_num_gt)
                }
                continue

            c_scores = scores_all[c_pred_mask]
            c_correct = correct_all[c_pred_mask]
            order = np.argsort(-c_scores)
            c_correct = c_correct[order]

            tp = np.cumsum(c_correct[:, 0])
            fp = np.cumsum(~c_correct[:, 0])
            rec = tp / max(1, c_num_gt)
            prec = tp / (tp + fp + 1e-16)
            ap = compute_ap_from_pr(rec, prec)

            curves[c] = {
                "recall": rec,
                "precision": prec,
                "ap50": ap,
                "num_gt": int(c_num_gt)
            }
        return curves

    def compute_f1_confidence_curve(self) -> Dict[str, Any]:
        """
        Computes F1-score across a range of confidence thresholds [0.05, 0.95].
        """
        if not self.stats_box:
            return {"thresholds": [], "f1_scores": [], "best_threshold": 0.5, "best_f1": 0.0}

        scores_all = np.concatenate([s[1] for s in self.stats_box], axis=0) if self.stats_box else np.empty(0, dtype=np.float32)
        correct_all = np.concatenate([s[0] for s in self.stats_box], axis=0) if self.stats_box else np.empty((0, len(self.iou_thresholds)), dtype=bool)
        gt_labels_all = np.concatenate([s[3] for s in self.stats_box], axis=0) if self.stats_box else np.empty(0, dtype=np.int64)
        total_gt = max(1, len(gt_labels_all))

        if len(scores_all) == 0:
            return {"thresholds": [], "f1_scores": [], "best_threshold": 0.5, "best_f1": 0.0}

        thresholds = np.linspace(0.05, 0.95, 50)
        f1_scores = []
        is_tp = correct_all[:, 0] if correct_all.shape[1] > 0 else np.zeros(len(scores_all), dtype=bool)

        for th in thresholds:
            keep = (scores_all >= th)
            tp_count = np.sum(is_tp[keep])
            total_pred = np.sum(keep)
            p = tp_count / (total_pred + 1e-16)
            r = tp_count / total_gt
            f1 = 2 * p * r / (p + r + 1e-16)
            f1_scores.append(float(f1))

        f1_arr = np.array(f1_scores)
        best_idx = int(np.argmax(f1_arr)) if len(f1_arr) else 0
        return {
            "thresholds": thresholds.tolist(),
            "f1_scores": f1_scores,
            "best_threshold": float(thresholds[best_idx]) if len(thresholds) else 0.5,
            "best_f1": float(f1_arr[best_idx]) if len(f1_arr) else 0.0,
        }

    def compute_confidence_distribution(self) -> Dict[str, Any]:
        """
        Extracts confidence scores for True Positives (TP) vs False Positives (FP).
        """
        if not self.stats_box:
            return {"tp_scores": [], "fp_scores": []}

        scores_all = np.concatenate([s[1] for s in self.stats_box], axis=0) if self.stats_box else np.empty(0, dtype=np.float32)
        correct_all = np.concatenate([s[0] for s in self.stats_box], axis=0) if self.stats_box else np.empty((0, len(self.iou_thresholds)), dtype=bool)

        if len(scores_all) == 0 or len(correct_all) == 0:
            return {"tp_scores": [], "fp_scores": []}

        is_tp = correct_all[:, 0]
        tp_scores = scores_all[is_tp].tolist()
        fp_scores = scores_all[~is_tp].tolist()
        return {"tp_scores": tp_scores, "fp_scores": fp_scores}
