"""Verification and regression test suite for FAZ 13 (Calibration, OOD, Uncertainty and Reliability).

Covers Sections 13.1 through 13.10 of STV Master Engineering Plan 2026:
- 13.1: Independent CalibrationSplit and zero-leakage enforcement
- 13.2: Temperature, Platt, and Isotonic calibration, ECE, MCE, Brier score
- 13.3: Mahalanobis, Cosine prototype, and Energy OOD detection with AUROC
- 13.4: Selective prediction and risk-coverage curve (AURC)
- 13.5: Dirichlet Evidential Deep Learning and Ensemble uncertainty decomposition
- 13.6: Kalman state covariance spatial propagation into track uncertainty
- 13.7: STVResult reliability semantics and serialization roundtrip
- 13.8: Confidence threshold cost-utility decision curve optimization
- 13.9: Multi-signal photometric, embedding, and confidence drift alarms
- 13.10: Strict governance gate preventing automated retraining without human audit sign-off
"""

import math
import numpy as np
import pytest
import torch

from spaceteknopolivision.uncertainty.calibration_split import (
    CalibrationSplit,
    CalibrationManifest,
)
from spaceteknopolivision.uncertainty.calibrators import (
    TemperatureScalingCalibrator,
    PlattScalingCalibrator,
    IsotonicCalibrator,
    compute_calibration_metrics,
)
from spaceteknopolivision.uncertainty.ood_detectors import (
    MahalanobisOODDetector,
    CosinePrototypeOODDetector,
    EnergyOODDetector,
    compute_ood_metrics,
)
from spaceteknopolivision.uncertainty.selective_prediction import (
    SelectivePredictor,
    compute_risk_coverage_curve,
)
from spaceteknopolivision.uncertainty.evidential_ensemble import (
    EvidentialUncertaintyEstimator,
    EnsembleUncertaintyEstimator,
)
from spaceteknopolivision.uncertainty.kalman_propagator import (
    KalmanUncertaintyPropagator,
)
from spaceteknopolivision.uncertainty.result_semantics import (
    UncertaintyRecord,
    ReliabilityContract,
    compute_image_quality_score,
)
from spaceteknopolivision.uncertainty.decision_curve import (
    CostUtilityDecisionCurve,
)
from spaceteknopolivision.uncertainty.drift_detector import (
    DataDriftDetector,
    DriftSeverity,
)
from spaceteknopolivision.uncertainty.governance import (
    DriftGovernanceGate,
    GovernanceViolationError,
    AuditTicket,
)
from spaceteknopolivision.engine.vision_engine import STVResult, VisionEngine


# ---------------------------------------------------------------------------
# 13.1 Calibration Split Isolation & Lineage
# ---------------------------------------------------------------------------
def test_calibration_split_isolation_and_manifest():
    """Verifies that CalibrationSplit detects data leakage and enforces zero overlap (13.1)."""
    # Overlapping calibration and train splits must raise ValueError
    with pytest.raises(ValueError, match="Data leakage detected"):
        CalibrationSplit(
            cal_ids=["img_1", "img_2", "img_3"],
            train_ids=["img_3", "img_4", "img_5"],
            test_ids=["img_6"],
        )

    # Overlapping calibration and test splits must raise ValueError
    with pytest.raises(ValueError, match="Data leakage detected"):
        CalibrationSplit(
            cal_ids=["img_1", "img_2"],
            train_ids=["img_3", "img_4"],
            test_ids=["img_2", "img_5"],
        )

    # Valid 3-way partition
    all_ids = [f"sample_{i}" for i in range(100)]
    train_ids, cal_split, test_ids = CalibrationSplit.create_three_way_split(
        all_ids, train_ratio=0.7, cal_ratio=0.15, test_ratio=0.15, seed=42
    )

    assert len(train_ids) == 70
    assert len(cal_split.cal_ids) == 15
    assert len(test_ids) == 15

    # Zero leakage check
    cal_set = set(cal_split.cal_ids)
    assert len(cal_set.intersection(set(train_ids))) == 0
    assert len(cal_set.intersection(set(test_ids))) == 0

    manifest = cal_split.generate_manifest()
    assert manifest.num_samples == 15
    assert len(manifest.split_hash) == 64  # SHA-256


# ---------------------------------------------------------------------------
# 13.2 Probability Calibration, ECE, Brier, and Reliability Diagrams
# ---------------------------------------------------------------------------
def test_ece_brier_and_reliability_diagram():
    """Verifies analytical accuracy of ECE, MCE, Brier score, and binning (13.2)."""
    # Perfectly calibrated synthetic sample: confidences exactly equal accuracies
    confs = [0.1] * 10 + [0.5] * 10 + [0.9] * 10
    accs = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0] + [1] * 5 + [0] * 5 + [1] * 9 + [0] * 1
    # Bins: 0.1 has 1/10=0.1 accuracy; 0.5 has 5/10=0.5 accuracy; 0.9 has 9/10=0.9 accuracy.
    diag = compute_calibration_metrics(confs, accs, num_bins=10, strategy="equal_width")
    assert diag.ece < 0.05
    assert diag.brier_score >= 0.0
    assert len(diag.bins) == 10


def test_temperature_platt_and_isotonic_calibrators():
    """Verifies that Temperature Scaling, Platt, and Isotonic calibrators improve calibration (13.2)."""
    rng = np.random.RandomState(42)
    n = 600
    k = 4
    # Overconfident logits
    logits = rng.randn(n, k) * 3.5
    labels = rng.randint(0, k, size=n)
    for i in range(n):
        logits[i, labels[i]] += 2.0

    # Uncalibrated baseline metrics
    uncal_probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    uncal_preds = np.argmax(uncal_probs, axis=1)
    uncal_confs = np.max(uncal_probs, axis=1)
    uncal_accs = (uncal_preds == labels).astype(float)
    uncal_diag = compute_calibration_metrics(uncal_confs, uncal_accs, uncal_probs, labels)

    # 1. Temperature Scaling
    temp_cal = TemperatureScalingCalibrator()
    temp_cal.fit(logits[:300], labels[:300])
    assert temp_cal.temperature > 1.0  # Overconfident logits require T > 1

    cal_probs = temp_cal.calibrate(logits[300:])
    cal_preds = np.argmax(cal_probs, axis=1)
    cal_confs = np.max(cal_probs, axis=1)
    cal_accs = (cal_preds == labels[300:]).astype(float)
    cal_diag = compute_calibration_metrics(cal_confs, cal_accs, cal_probs, labels[300:])

    # Temperature scaling must significantly reduce ECE on held-out test data
    assert cal_diag.ece < uncal_diag.ece

    # 2. Platt Scaling
    platt_cal = PlattScalingCalibrator()
    scores = np.max(logits, axis=1)
    platt_cal.fit(scores[:300], (labels[:300] == 0).astype(float))
    platt_probs = platt_cal.calibrate(scores[300:])
    assert np.all(platt_probs >= 0.0) and np.all(platt_probs <= 1.0)

    # 3. Isotonic Calibration
    iso_cal = IsotonicCalibrator()
    iso_cal.fit(scores[:300], (labels[:300] == 0).astype(float))
    iso_probs = iso_cal.calibrate(scores[300:])
    assert np.all(iso_probs >= 0.0) and np.all(iso_probs <= 1.0)


# ---------------------------------------------------------------------------
# 13.3 Out-of-Distribution Proxy Baselines & Metrics
# ---------------------------------------------------------------------------
def test_ood_detection_mahalanobis_cosine_energy():
    """Verifies AUROC > 0.85 and FPR@95%TPR discrimination for OOD detectors (13.3)."""
    rng = np.random.RandomState(42)
    dim = 16

    # In-distribution clusters centered at +2 and -2
    in_feats_c0 = rng.randn(100, dim) * 0.8 + 2.0
    in_feats_c1 = rng.randn(100, dim) * 0.8 - 2.0
    in_feats = np.concatenate([in_feats_c0, in_feats_c1], axis=0)
    in_labels = np.concatenate([np.zeros(100), np.ones(100)])

    # OOD features far away from both clusters
    ood_feats = rng.randn(100, dim) * 1.0 + 8.0

    # 1. Mahalanobis Detector
    maha_det = MahalanobisOODDetector().fit(in_feats[:150], in_labels[:150])
    in_scores = maha_det.score(in_feats[150:])
    ood_scores = maha_det.score(ood_feats)
    res_maha = compute_ood_metrics(in_scores, ood_scores, higher_is_ood=True)
    assert res_maha.auroc > 0.90
    assert res_maha.fpr_at_95_tpr < 0.20

    # 2. Cosine Prototype Detector
    cos_det = CosinePrototypeOODDetector().fit(in_feats[:150], in_labels[:150])
    in_cos_scores = cos_det.score(in_feats[150:])
    # Directionally distinct OOD features
    ood_directional = rng.randn(100, dim) * 0.5
    ood_directional[:, :dim//2] += 2.0
    ood_directional[:, dim//2:] -= 2.0
    ood_cos_scores = cos_det.score(ood_directional)
    res_cos = compute_ood_metrics(in_cos_scores, ood_cos_scores, higher_is_ood=True)
    assert res_cos.auroc > 0.85

    # 3. Energy Detector on logits
    energy_det = EnergyOODDetector(temperature=1.0)
    in_logits = rng.randn(50, 4) + 3.0  # high confidence -> low energy
    ood_logits = rng.randn(50, 4) * 0.1  # uniform / low confidence -> high energy
    in_energy = energy_det.score(in_logits)
    ood_energy = energy_det.score(ood_logits)
    res_energy = compute_ood_metrics(in_energy, ood_energy, higher_is_ood=True)
    assert res_energy.auroc > 0.80


# ---------------------------------------------------------------------------
# 13.4 Selective Prediction and Risk-Coverage Curves
# ---------------------------------------------------------------------------
def test_selective_prediction_and_aurc():
    """Verifies that abstention lowers selective risk and computes AURC (13.4)."""
    # 100 predictions: high confidence are correct, low confidence have errors
    rng = np.random.RandomState(42)
    confs = np.linspace(0.95, 0.20, 100)
    # Errors mostly at the tail
    errors = np.array([0] * 80 + [1] * 20)
    # Shuffle slightly
    perm = rng.permutation(100)
    confs = confs[perm]
    errors = errors[perm]

    report = compute_risk_coverage_curve(confs, errors, num_steps=20)
    assert report.aurc > 0.0
    assert report.full_coverage_risk == 0.20
    # Lowest coverage should have risk <= full coverage risk
    assert report.curve[0].risk <= report.full_coverage_risk

    predictor = SelectivePredictor(accept_threshold=0.80, reject_threshold=0.40)
    assert predictor.decide(0.85) == "accept"
    assert predictor.decide(0.60) == "review_needed"
    assert predictor.decide(0.30) == "reject"

    thresh = predictor.calibrate_threshold_for_risk(confs, errors, target_risk=0.05)
    assert 0.0 <= thresh <= 1.0


# ---------------------------------------------------------------------------
# 13.5 Evidential & Ensemble Uncertainty Decomposition
# ---------------------------------------------------------------------------
def test_evidential_and_ensemble_uncertainty():
    """Verifies Dirichlet evidential separation of aleatoric vs epistemic uncertainty (13.5)."""
    # 1. Evidential Estimator
    edl = EvidentialUncertaintyEstimator()
    # High confidence on class 0
    logits_confident = np.array([[10.0, -2.0, -2.0]])
    res_conf = edl.estimate(logits_confident)
    assert res_conf.epistemic_uncertainty[0] < 0.25  # lots of evidence -> low epistemic mass

    # Near-zero logits (no evidence -> high epistemic vacuity)
    logits_unseen = np.array([[-5.0, -5.0, -5.0]])
    res_unseen = edl.estimate(logits_unseen)
    assert res_unseen.epistemic_uncertainty[0] > 0.70  # high epistemic mass

    # 2. Ensemble Estimator
    ens = EnsembleUncertaintyEstimator()
    # 5 ensemble passes with perfect agreement
    pass_agree = np.tile(np.array([[0.8, 0.1, 0.1]]), (5, 1, 1))  # [5, 1, 3]
    res_agree = ens.estimate(pass_agree)
    assert res_agree.epistemic_uncertainty[0] < 0.01  # zero variance across passes

    # 5 ensemble passes with heavy disagreement
    pass_disagree = np.array([
        [[0.9, 0.05, 0.05]],
        [[0.05, 0.9, 0.05]],
        [[0.05, 0.05, 0.9]],
        [[0.8, 0.1, 0.1]],
        [[0.1, 0.8, 0.1]],
    ])  # [5, 1, 3]
    res_disagree = ens.estimate(pass_disagree)
    assert res_disagree.epistemic_uncertainty[0] > 0.30  # high variance


# ---------------------------------------------------------------------------
# 13.6 Kalman Spatial Covariance Propagation
# ---------------------------------------------------------------------------
def test_kalman_spatial_covariance_propagation():
    """Verifies extraction of spatial error ellipse from Kalman tracking covariance (13.6)."""
    prop = KalmanUncertaintyPropagator(max_position_sigma=50.0)

    # State covariance P with high uncertainty along x (var_x=400, var_y=25)
    cov_8x8 = np.eye(8)
    cov_8x8[0, 0] = 400.0  # sigma_x = 20
    cov_8x8[1, 1] = 25.0   # sigma_y = 5
    cov_8x8[0, 1] = cov_8x8[1, 0] = 10.0

    track_unc = prop.propagate(cov_8x8, pos_indices=(0, 1))
    assert math.isclose(track_unc.sigma_x, 20.0, rel_tol=1e-3)
    assert math.isclose(track_unc.sigma_y, 5.0, rel_tol=1e-3)
    assert track_unc.ellipse_semi_major >= track_unc.ellipse_semi_minor
    assert 0.0 <= track_unc.spatial_uncertainty_score <= 1.0

    # Confidence modulation: high spatial uncertainty penalizes raw detection confidence
    mod_conf = prop.modulate_detection_confidence(0.90, track_unc, penalty_weight=0.30)
    assert mod_conf < 0.90


# ---------------------------------------------------------------------------
# 13.7 STVResult Reliability Semantics & Serialization
# ---------------------------------------------------------------------------
def test_stv_result_reliability_semantics_and_serialization():
    """Verifies explicit field separation in STVResult and serialization roundtrip (13.7)."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Populate noise in image to test quality computation
    img[10:90, 10:90] = 200
    quality = compute_image_quality_score(img)
    assert 0.0 <= quality <= 1.0

    uncertainty_dict = {
        "aleatoric": 0.12,
        "epistemic": 0.05,
        "spatial_covariance": [[4.0, 0.2], [0.2, 4.0]],
        "method": "temperature_scaling",
    }

    result = STVResult(
        orig_img=img,
        boxes=torch.tensor([[10, 10, 50, 50]], dtype=torch.float32),
        scores=torch.tensor([0.92], dtype=torch.float32),
        labels=torch.tensor([0], dtype=torch.int64),
        uncertainties=[uncertainty_dict],
        ood_scores=[0.08],
        ood_statuses=["in_distribution"],
        decisions=["accept"],
        quality_scores=[quality],
        calibration_version="calib_v1_temp_scaling",
    )

    data = result.to_dict()
    assert data["uncertainties"] == [uncertainty_dict]
    assert data["ood_scores"] == [0.08]
    assert data["ood_statuses"] == ["in_distribution"]
    assert data["decisions"] == ["accept"]
    assert data["calibration_version"] == "calib_v1_temp_scaling"

    # Test roundtrip deserialization
    recon = STVResult.from_dict(data, orig_img=img)
    assert recon.calibration_version == "calib_v1_temp_scaling"
    assert recon.decisions == ["accept"]
    assert recon.uncertainties[0]["aleatoric"] == 0.12


# ---------------------------------------------------------------------------
# 13.8 Cost-Utility Decision Curve
# ---------------------------------------------------------------------------
def test_cost_utility_decision_curve():
    """Verifies cost curve minimization under asymmetric penalties (13.8)."""
    curve = CostUtilityDecisionCurve(cost_fp=10.0, cost_fn=50.0, cost_review=2.0)

    confs = np.array([0.95, 0.90, 0.85, 0.60, 0.55, 0.40, 0.20, 0.15])
    preds = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    targets = np.array([1, 1, 1, 0, 1, 0, 0, 0])  # sample 3 is FP, sample 4 is FN

    report = curve.evaluate(confs, preds, targets, num_thresholds=20)
    assert report.minimal_cost <= report.baseline_cost_no_review
    assert len(report.points) == 20
    assert 0.0 < report.optimal_threshold < 1.0


# ---------------------------------------------------------------------------
# 13.9 Multi-Signal Drift Alarms
# ---------------------------------------------------------------------------
def test_drift_alarms():
    """Verifies photometric, embedding, and prediction drift surveillance (13.9)."""
    detector = DataDriftDetector()
    rng = np.random.RandomState(42)

    # 1. Photometric drift check
    ref_lum = rng.normal(120.0, 15.0, size=200)
    curr_lum_stable = rng.normal(120.0, 15.0, size=200)
    curr_lum_drifted = rng.normal(160.0, 25.0, size=200)

    metric_stable = detector.check_photometric_drift(ref_lum, curr_lum_stable)
    assert metric_stable.severity == DriftSeverity.NORMAL

    metric_drifted = detector.check_photometric_drift(ref_lum, curr_lum_drifted)
    assert metric_drifted.severity in (DriftSeverity.WARNING, DriftSeverity.CRITICAL)

    # 2. Embedding drift check
    ref_emb = rng.randn(100, 16)
    curr_emb_drifted = rng.randn(100, 16) + 2.5
    emb_metric = detector.check_embedding_drift(ref_emb, curr_emb_drifted)
    assert emb_metric.severity == DriftSeverity.CRITICAL

    # 3. Batch audit consolidated alarm
    alarm = detector.analyze_batch(
        ref_data={"luminance": ref_lum, "embeddings": ref_emb},
        curr_data={"luminance": curr_lum_drifted, "embeddings": curr_emb_drifted},
    )
    assert alarm.overall_severity == DriftSeverity.CRITICAL
    assert "DO NOT AUTO-RETRAIN" in alarm.recommended_action


# ---------------------------------------------------------------------------
# 13.10 Strict Governance Gate & Anti-Auto-Retrain Enforcement
# ---------------------------------------------------------------------------
def test_drift_governance_gate_blocks_auto_retrain():
    """Verifies strict governance blocking automatic retraining or unverified promotion (13.10)."""
    gate = DriftGovernanceGate()

    # Rule 1: Attempting auto_retrain_requested=True must immediately raise GovernanceViolationError
    with pytest.raises(GovernanceViolationError, match="strictly prohibited by STV Engineering Governance 13.10"):
        gate.verify_retraining_permission(auto_retrain_requested=True)

    # Rule 2: Active drift alarm cannot proceed without an approved AuditTicket
    rng = np.random.RandomState(42)
    det = DataDriftDetector()
    alarm = det.analyze_batch(
        ref_data={"luminance": rng.normal(100, 10, 100)},
        curr_data={"luminance": rng.normal(180, 20, 100)},
    )
    assert alarm.overall_severity in (DriftSeverity.WARNING, DriftSeverity.CRITICAL)

    # Fails when no ticket provided
    with pytest.raises(GovernanceViolationError, match="requires a valid, approved AuditTicket"):
        gate.verify_retraining_permission(alarm=alarm, audit_ticket=None)

    # Fails when ticket is only PENDING_REVIEW
    ticket = gate.create_ticket_from_alarm(alarm)
    assert ticket.status == "PENDING_REVIEW"
    with pytest.raises(GovernanceViolationError, match="status 'PENDING_REVIEW'"):
        gate.verify_retraining_permission(alarm=alarm, audit_ticket=ticket)

    # Succeeds once human auditor formally signs and approves ticket
    ticket.approve(auditor_name="Lead MLE Engineer", notes="Verified domain drift due to seasonal sunlight shift.")
    assert ticket.status == "AUDITED_APPROVED"
    assert ticket.signature is not None
    assert gate.verify_retraining_permission(alarm=alarm, audit_ticket=ticket) is True
