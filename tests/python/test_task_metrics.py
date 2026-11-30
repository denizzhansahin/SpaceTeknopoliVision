"""Tests for Task Evaluation Metrics Suite (Phase Y3)."""

import numpy as np
import pytest

from spaceteknopolivision.evaluation.task_metrics import (
    compute_dice_coefficient,
    compute_panoptic_quality,
    compute_pck,
    compute_pose_oks,
    compute_retrieval_metrics,
    compute_semantic_miou,
)


class TestSemanticMetrics:
    """Tests for mIoU and Dice segmentation metrics."""

    def test_semantic_miou_perfect_match(self):
        gt = np.array([
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [2, 2, 2, 2],
        ], dtype=np.int32)
        pred = gt.copy()

        res = compute_semantic_miou(pred, gt, num_classes=3)
        assert np.isclose(res["miou"], 1.0)
        assert res["valid_classes"] == 3
        assert np.isclose(res["class_iou"][0], 1.0)
        assert np.isclose(res["class_iou"][1], 1.0)
        assert np.isclose(res["class_iou"][2], 1.0)

    def test_semantic_miou_partial_and_ignore(self):
        gt = np.array([
            [0, 0, 1, 1],
            [0, 0, 255, 255],  # 255 is ignore
        ], dtype=np.int32)
        pred = np.array([
            [0, 1, 1, 1],
            [0, 0, 1, 0],
        ], dtype=np.int32)

        res = compute_semantic_miou(pred, gt, num_classes=2, ignore_index=255)
        # Class 0: GT has 4 pixels: (0,0), (0,1), (1,0), (1,1).
        # Pred has 0 at (0,0), (1,0), (1,1). (0,1) is predicted as 1.
        # Intersection = 3, Union = 4. IoU = 3/4 = 0.75
        # Class 1: GT has 2 pixels: (0,2), (0,3).
        # Pred has 1 at (0,1), (0,2), (0,3).
        # Intersection = 2, Union = 3. IoU = 2/3 = 0.666667
        assert np.isclose(res["class_iou"][0], 0.75, atol=1e-3)
        assert np.isclose(res["class_iou"][1], 2.0 / 3.0, atol=1e-3)

    def test_dice_coefficient(self):
        gt = np.array([[1, 1], [0, 0]], dtype=np.int32)
        pred = np.array([[1, 0], [0, 0]], dtype=np.int32)

        res = compute_dice_coefficient(pred, gt, num_classes=2)
        # Class 1: GT has 2, Pred has 1, Inter has 1 -> Dice = 2*1 / (2+1) = 2/3
        assert np.isclose(res["class_dice"][1], 2.0 / 3.0, atol=1e-3)


class TestPanopticQuality:
    """Tests for Panoptic Quality (PQ = SQ * RQ)."""

    def test_panoptic_quality_exact_match(self):
        pan_map = np.zeros((20, 20), dtype=np.int32)
        pan_map[0:10, :] = 1
        pan_map[10:, :] = 2

        segments = [
            {"id": 1, "category_id": 1, "is_thing": True, "area": 200},
            {"id": 2, "category_id": 2, "is_thing": False, "area": 200},
        ]

        pred = {"panoptic_map": pan_map, "segments_info": segments}
        gt = {"panoptic_map": pan_map, "segments_info": segments}

        res = compute_panoptic_quality(pred, gt)
        assert np.isclose(res["pq"], 1.0)
        assert np.isclose(res["sq"], 1.0)
        assert np.isclose(res["rq"], 1.0)
        assert np.isclose(res["pq_th"], 1.0)
        assert np.isclose(res["pq_st"], 1.0)

    def test_panoptic_quality_false_positive_and_negative(self):
        pan_pred = np.zeros((10, 10), dtype=np.int32)
        pan_pred[:, :] = 1  # Only segment 1
        pred_segs = [{"id": 1, "category_id": 1, "is_thing": True, "area": 100}]

        pan_gt = np.zeros((10, 10), dtype=np.int32)
        pan_gt[:, :] = 2  # Only segment 2 of different category 2
        gt_segs = [{"id": 2, "category_id": 2, "is_thing": True, "area": 100}]

        res = compute_panoptic_quality(
            {"panoptic_map": pan_pred, "segments_info": pred_segs},
            {"panoptic_map": pan_gt, "segments_info": gt_segs},
        )
        assert np.isclose(res["pq"], 0.0)
        assert np.isclose(res["sq"], 0.0)
        assert np.isclose(res["rq"], 0.0)


class TestPoseMetrics:
    """Tests for Keypoint metrics (OKS, PCK)."""

    def test_pose_oks_identity(self):
        kpts = np.array([
            [[10.0, 10.0, 2.0], [20.0, 20.0, 2.0], [30.0, 30.0, 2.0]],
        ], dtype=np.float32)

        oks = compute_pose_oks(kpts, kpts, areas=np.array([100.0], dtype=np.float32))
        assert oks.shape == (1, 1)
        assert np.isclose(oks[0, 0], 1.0, atol=1e-4)

    def test_pose_oks_decay_with_distance(self):
        gt = np.array([[[10.0, 10.0, 2.0]]], dtype=np.float32)
        pred_close = np.array([[[10.1, 10.1, 2.0]]], dtype=np.float32)
        pred_far = np.array([[[15.0, 15.0, 2.0]]], dtype=np.float32)

        oks_close = compute_pose_oks(pred_close, gt)[0, 0]
        oks_far = compute_pose_oks(pred_far, gt)[0, 0]
        assert oks_close > oks_far
        assert 0.0 <= oks_far < 1.0

    def test_pck_metric(self):
        gt = np.array([[[0.0, 0.0], [10.0, 10.0]]], dtype=np.float32)
        # Shift keypoint 0 by 1.0 pixel, keypoint 1 by 0.0
        pred = np.array([[[1.0, 0.0], [10.0, 10.0]]], dtype=np.float32)

        # Scale is 10.0, threshold is 0.2 -> max error is 2.0
        # Both keypoints error <= 2.0, so PCK = 1.0
        pck = compute_pck(pred, gt, threshold=0.2, ref_scale=10.0)
        assert np.isclose(pck, 1.0)

        # Stricter threshold 0.05 -> max error 0.5. Keypoint 0 error is 1.0 > 0.5 -> PCK = 0.5
        pck_strict = compute_pck(pred, gt, threshold=0.05, ref_scale=10.0)
        assert np.isclose(pck_strict, 0.5)


class TestRetrievalMetrics:
    """Tests for visual retrieval and embedding ranking metrics."""

    def test_retrieval_perfect_ranking(self):
        # 3 queries and 3 matching gallery items with identical representations
        q_emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        g_emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        q_labels = ["cat", "dog", "car"]
        g_labels = ["cat", "dog", "car"]

        res = compute_retrieval_metrics(q_emb, g_emb, q_labels, g_labels, topk=(1, 2, 3))
        assert np.isclose(res["recall@1"], 1.0)
        assert np.isclose(res["recall@2"], 1.0)
        assert np.isclose(res["mrr"], 1.0)
        assert np.isclose(res["map"], 1.0)

    def test_retrieval_imperfect_ranking(self):
        # Query 0 closest to gallery 1 (dog), but true label is cat (gallery 0)
        q_emb = np.array([[0.1, 0.9]], dtype=np.float32)
        g_emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        q_labels = ["cat"]
        g_labels = ["cat", "dog"]

        res = compute_retrieval_metrics(q_emb, g_emb, q_labels, g_labels, topk=(1, 2))
        assert np.isclose(res["recall@1"], 0.0)
        assert np.isclose(res["recall@2"], 1.0)
        # First match is at position 2 -> MRR = 1/2 = 0.5
        assert np.isclose(res["mrr"], 0.5)
