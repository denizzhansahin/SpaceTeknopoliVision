"""Unit and integration tests for evaluation, calibration, and trustworthy outputs (Faz X5)."""

import math
import numpy as np
import pytest

from spaceteknopolivision.evaluation import (
    DetectionPrediction,
    GroundTruthInstance,
    TaskMetricEvaluator,
    compute_box_iou,
    compute_mask_iou,
    compute_interpolated_ap,
    compute_ece,
    compute_brier_score,
    compute_nll,
    generate_calibration_report,
    SizeCategory,
    SliceEvaluator,
    classify_size,
    compute_evidential_uncertainty,
    SelectivePredictor,
    compute_risk_coverage,
    OODDetector,
    compute_auroc,
    compare_models,
    ModelCardSummary,
)


def test_box_and_mask_iou():
    # Box IoU
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (5.0, 0.0, 15.0, 10.0)  # Intersection is [5,0,10,10], area=50. Union = 100 + 100 - 50 = 150. IoU = 50/150 = 1/3
    iou = compute_box_iou(box_a, box_b)
    assert math.isclose(iou, 1.0 / 3.0, rel_tol=1e-3)

    # Identical box
    assert math.isclose(compute_box_iou(box_a, box_a), 1.0, rel_tol=1e-3)

    # Disjoint box
    box_c = (20.0, 20.0, 30.0, 30.0)
    assert compute_box_iou(box_a, box_c) == 0.0

    # Mask IoU
    m1 = np.zeros((20, 20), dtype=np.uint8)
    m2 = np.zeros((20, 20), dtype=np.uint8)
    m1[:10, :10] = 1
    m2[5:15, :10] = 1
    # Intersection: 5*10 = 50. Union: 100 + 100 - 50 = 150. IoU = 1/3
    mask_iou = compute_mask_iou(m1, m2)
    assert math.isclose(mask_iou, 1.0 / 3.0, rel_tol=1e-3)


def test_interpolated_ap():
    recalls = np.array([0.1, 0.4, 0.7, 1.0])
    precisions = np.array([1.0, 0.8, 0.5, 0.2])
    ap = compute_interpolated_ap(recalls, precisions, num_points=101)
    assert 0.0 < ap < 1.0
    # Empty
    assert compute_interpolated_ap(np.empty(0), np.empty(0)) == 0.0


def test_task_metric_evaluator_detection():
    evaluator = TaskMetricEvaluator()

    # Image 1: 1 GT (cat 0), 1 correct Pred (cat 0, score 0.95), 1 false positive (cat 1, score 0.8)
    # Image 2: 1 GT (cat 1), 1 correct Pred (cat 1, score 0.9)
    gt1 = [GroundTruthInstance(box=(10.0, 10.0, 50.0, 50.0), category_id=0)]
    pred1 = [
        DetectionPrediction(box=(11.0, 10.0, 50.0, 50.0), score=0.95, category_id=0),
        DetectionPrediction(box=(100.0, 100.0, 120.0, 120.0), score=0.80, category_id=1),
    ]

    gt2 = [GroundTruthInstance(box=(20.0, 20.0, 80.0, 80.0), category_id=1)]
    pred2 = [
        DetectionPrediction(box=(20.0, 21.0, 80.0, 80.0), score=0.90, category_id=1),
    ]

    report = evaluator.evaluate([pred1, pred2], [gt1, gt2])

    assert report.total_ground_truths == 2
    assert report.total_predictions == 3
    assert report.true_positives_50 == 2
    assert report.false_positives_50 == 1
    assert report.false_negatives_50 == 0
    assert report.map_50 > 0.90
    assert 0 in report.per_class
    assert 1 in report.per_class
    d = report.to_dict()
    assert "map_50" in d
    assert "confusion_matrix_50" in d


def test_task_metric_evaluator_mask():
    evaluator = TaskMetricEvaluator(iou_thresholds=[0.50])
    m_gt = np.zeros((50, 50), dtype=np.uint8)
    m_gt[10:40, 10:40] = 1

    m_pred = np.zeros((50, 50), dtype=np.uint8)
    m_pred[10:40, 10:40] = 1

    gt = [[GroundTruthInstance(box=(10, 10, 40, 40), category_id=0, mask=m_gt)]]
    pred = [[DetectionPrediction(box=(10, 10, 40, 40), score=0.99, category_id=0, mask=m_pred)]]

    report = evaluator.evaluate(pred, gt, use_mask=True)
    assert report.is_mask_metric is True
    assert report.map_50 == 1.0


def test_calibration_ece_equal_width_and_mass():
    # Perfectly calibrated scenario: 100 samples with confidence 0.8, exactly 80 correct
    confs = np.full(100, 0.8)
    accs = np.zeros(100)
    accs[:80] = 1.0

    ece_w, mce_w, bins_w = compute_ece(confs, accs, num_bins=10, strategy="equal_width")
    assert ece_w < 0.05
    assert mce_w < 0.05

    # Equal mass: 5 bins of 20 samples each, calibrated
    confs_m = np.repeat([0.2, 0.4, 0.6, 0.8, 1.0], 20)
    accs_m = np.concatenate([
        np.array([1.0] * 4 + [0.0] * 16),
        np.array([1.0] * 8 + [0.0] * 12),
        np.array([1.0] * 12 + [0.0] * 8),
        np.array([1.0] * 16 + [0.0] * 4),
        np.array([1.0] * 20),
    ])
    ece_m, mce_m, bins_m = compute_ece(confs_m, accs_m, num_bins=5, strategy="equal_mass")
    assert ece_m < 0.05
    assert mce_m < 0.05

    # Overconfident scenario: confidence 0.95, accuracy 0.50
    over_confs = np.full(100, 0.95)
    over_accs = np.zeros(100)
    over_accs[:50] = 1.0
    bad_ece, bad_mce, _ = compute_ece(over_confs, over_accs, num_bins=10)
    assert bad_ece > 0.40
    assert bad_mce > 0.40


def test_brier_and_nll_scores():
    # 3-class prediction
    probs = np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.2, 0.2, 0.6],
    ])
    targets = np.array([0, 1, 2])

    brier = compute_brier_score(probs, targets)
    assert brier < 0.30

    nll = compute_nll(probs, targets)
    assert nll < 0.50

    report = generate_calibration_report(
        confidences=[0.8, 0.7, 0.6],
        accuracies=[1, 1, 1],
        probabilities=probs,
        targets=targets,
        num_bins=5,
    )
    assert report.ece < 0.35
    rep_dict = report.to_dict()
    assert "brier_score" in rep_dict
    assert "bins" in rep_dict


def test_size_breakdown_and_worst_group():
    slice_eval = SliceEvaluator()

    # Small GT (10x10 = 100 px^2 < 1024)
    gt_small = GroundTruthInstance(box=(0, 0, 10, 10), category_id=0)
    pred_small_miss = DetectionPrediction(box=(100, 100, 110, 110), score=0.6, category_id=0)

    # Large GT (100x100 = 10000 px^2 >= 9216)
    gt_large = GroundTruthInstance(box=(0, 0, 100, 100), category_id=0)
    pred_large_hit = DetectionPrediction(box=(1, 1, 99, 99), score=0.95, category_id=0)

    preds = [[pred_small_miss, pred_large_hit]]
    gts = [[gt_small, gt_large]]

    size_breakdown = slice_eval.evaluate_by_size(preds, gts)
    assert "small" in size_breakdown
    assert "large" in size_breakdown
    assert size_breakdown["small"].recall_50 == 0.0
    assert size_breakdown["large"].recall_50 == 1.0

    # Identify worst group
    worst_rep = slice_eval.identify_worst_groups(
        size_breakdown, primary_metric="recall_50", failure_threshold=0.30
    )
    assert worst_rep.has_critical_failure is True
    assert worst_rep.worst_slices[0].slice_name == "size_small"
    assert worst_rep.disparity_gap == 1.0


def test_domain_breakdown():
    slice_eval = SliceEvaluator()

    gt1 = [GroundTruthInstance(box=(0, 0, 50, 50), category_id=0)]
    pred1 = [DetectionPrediction(box=(0, 0, 50, 50), score=0.9, category_id=0)]

    gt2 = [GroundTruthInstance(box=(0, 0, 50, 50), category_id=0)]
    pred2 = []  # Miss in foggy domain

    dom_res = slice_eval.evaluate_by_domain(
        [pred1, pred2],
        [gt1, gt2],
        sample_domains=["clear_day", "foggy_night"],
    )
    assert dom_res["clear_day"].recall_50 == 1.0
    assert dom_res["foggy_night"].recall_50 == 0.0


def test_evidential_uncertainty():
    # High evidence case (large logits)
    high_logits = np.array([[15.0, 0.0, 0.0]])
    profile_hi = compute_evidential_uncertainty(high_logits)
    assert profile_hi.predicted_classes[0] == 0
    assert profile_hi.probabilities[0, 0] > 0.80
    assert profile_hi.epistemic_uncertainty[0] < 0.25  # Low epistemic uncertainty
    assert profile_hi.is_out_of_distribution[0] == False

    # Low evidence / OOD case (small negative logits)
    low_logits = np.array([[-10.0, -10.0, -10.0]])
    profile_low = compute_evidential_uncertainty(low_logits, ood_threshold=0.35)
    assert profile_low.epistemic_uncertainty[0] > 0.90  # High epistemic uncertainty mass u ≈ K/S
    assert profile_low.is_out_of_distribution[0] == True


def test_selective_predictor():
    predictor = SelectivePredictor(min_confidence=0.70, max_epistemic=0.35)

    confs = np.array([0.95, 0.85, 0.40, 0.80])
    epistemic = np.array([0.10, 0.20, 0.15, 0.60])  # Last one has high epistemic uncertainty
    ground_truth = np.array([1, 2, 0, 1])
    preds = np.array([1, 2, 1, 1])

    decision = predictor.decide(confs, epistemic, ground_truth=ground_truth, predicted_classes=preds)
    # Accepted: index 0 and 1
    assert decision.coverage == 0.50  # 2 out of 4 accepted
    assert decision.accepted_accuracy == 1.0  # Both accepted predictions were correct!
    assert decision.rejection_rate == 0.50


def test_risk_coverage_curve():
    confs = [0.9, 0.8, 0.7, 0.6, 0.3]
    correctness = [1, 1, 1, 0, 0]

    report = compute_risk_coverage(confs, correctness, num_steps=5)
    assert len(report.curve) > 0
    # At low coverage (highest confidences), risk should be 0.0
    assert report.curve[0].risk == 0.0
    # Full coverage risk should be 2/5 = 0.40
    assert math.isclose(report.full_coverage_risk, 0.40)
    assert report.aurc > 0.0


def test_ood_detector_mahalanobis():
    detector = OODDetector(score_type="mahalanobis", threshold=3.0)

    # In-distribution data: 2D Gaussian centered around [5.0, 5.0]
    np.random.seed(42)
    id_data = np.random.randn(100, 2) + np.array([5.0, 5.0])
    detector.fit_in_distribution(id_data)

    # Test ID and OOD samples
    test_id = np.random.randn(30, 2) + np.array([5.0, 5.0])
    test_ood = np.random.randn(30, 2) + np.array([25.0, 25.0])  # far away

    eval_rep = detector.evaluate_ood(test_id, test_ood)
    assert eval_rep.auroc > 0.95
    assert eval_rep.false_acceptance_rate < 0.10
    assert eval_rep.out_of_distribution_mean_score > eval_rep.in_distribution_mean_score


def test_model_comparator_and_model_card():
    from spaceteknopolivision.evaluation.metrics import TaskMetricReport
    from spaceteknopolivision.evaluation.calibration import CalibrationReport

    # Model A: baseline
    rep_a_task = TaskMetricReport(
        map_50=0.75, map_75=0.55, map_50_95=0.50, mean_precision_50=0.78,
        mean_recall_50=0.72, mean_f1_50=0.75, total_ground_truths=100,
        total_predictions=110, true_positives_50=72, false_positives_50=20,
        false_negatives_50=28, per_class={},
    )
    rep_a_calib = CalibrationReport(
        ece=0.08, mce=0.15, brier_score=0.12, nll=0.35, num_bins=10,
        binning_strategy="equal_width", total_samples=100, bins=[],
    )

    # Model B: improved candidate
    rep_b_task = TaskMetricReport(
        map_50=0.82, map_75=0.62, map_50_95=0.56, mean_precision_50=0.85,
        mean_recall_50=0.80, mean_f1_50=0.82, total_ground_truths=100,
        total_predictions=105, true_positives_50=80, false_positives_50=15,
        false_negatives_50=20, per_class={},
    )
    rep_b_calib = CalibrationReport(
        ece=0.04, mce=0.09, brier_score=0.08, nll=0.25, num_bins=10,
        binning_strategy="equal_width", total_samples=100, bins=[],
    )

    comparison = compare_models(
        "STVNet_v1", rep_a_task, rep_a_calib,
        "STVNet_v2_RC", rep_b_task, rep_b_calib,
    )

    assert comparison.is_regression_free is True
    assert comparison.delta_map_50 > 0.05
    assert comparison.delta_ece < 0.0  # ECE decreased (improved)

    # Model Card summary
    card = ModelCardSummary(
        model_name="STVNet-MultiTask-Edge",
        model_revision="2.4.0",
        architecture="STV-Net-Aniso-BiFPN",
        intended_use="Autonomous crop and pest detection under varying field illumination",
        known_failure_modes=["High motion blur at vehicle speeds > 40 km/h", "Severe lens dust obstruction"],
        task_metrics={"mAP_50": 0.82, "mAP_50_95": 0.56},
        calibration_metrics={"ECE": 0.04, "Brier": 0.08},
        worst_group_metrics={"disparity_gap": 0.12, "has_critical_failure": False},
        ood_metrics={"FAR": 0.02, "FRR": 0.03, "AUROC": 0.98},
        hardware_target="Apple Silicon / ARM NEON / Jetson Orin",
        release_decision="APPROVED",
    )

    md = card.to_markdown()
    assert "# Model Card: STVNet-MultiTask-Edge" in md
    assert "APPROVED" in md
    d = card.to_dict()
    assert d["release_decision"] == "APPROVED"
