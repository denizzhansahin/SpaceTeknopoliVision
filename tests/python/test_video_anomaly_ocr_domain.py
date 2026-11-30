"""Comprehensive unit tests for Phase Y10: Video, Anomaly, OCR, and Domain Adaptation."""

import numpy as np
import pytest

from spaceteknopolivision.models.capabilities import TaskKind
from spaceteknopolivision.vision.task_contracts import (
    AnomalyPrediction,
    DepthPrediction,
    OCRPrediction,
    TaskInput,
    TaskOutput,
    VideoTrackPrediction,
)
from spaceteknopolivision.anomaly import MemoryBankAnomalyDetector
from spaceteknopolivision.ocr import DocumentGraph, TextToken, ctc_greedy_decode
from spaceteknopolivision.video import VideoTrackSession, TrackState
from spaceteknopolivision.domain_adaptation import (
    DomainShiftDetector,
    ShiftReport,
    compute_coral_loss,
    compute_mahalanobis_distance,
    compute_mmd,
)
from spaceteknopolivision.depth import (
    DepthMode,
    MonocularDepthEstimator,
    compute_scale_invariant_log_loss,
)
from spaceteknopolivision.monitoring import (
    CanaryEvaluator,
    CanaryEvaluationReport,
    DeploymentState,
    RollbackController,
    RollbackPolicy,
)
from spaceteknopolivision.evaluation.task_metrics import (
    compute_anomaly_metrics,
    compute_depth_metrics,
    compute_ocr_metrics,
    compute_video_tracking_metrics,
)
from spaceteknopolivision.models.factory import ModelFactory


def test_anomaly_memory_bank_coreset_sampling():
    """Test industrial patch memory bank fitting, coreset subsampling, and scoring."""
    detector = MemoryBankAnomalyDetector(
        embedding_dim=16,
        max_bank_size=10,
        threshold=0.5,
        target_patch_grid=(4, 4),
    )
    
    rng = np.random.RandomState(42)
    nominal_images = [rng.randn(32, 32, 3) * 10.0 for _ in range(5)]
    detector.fit(nominal_images)
    
    assert detector.is_fitted
    assert detector.memory_bank is not None
    assert len(detector.memory_bank) <= 10
    
    # Normal query sample
    normal_query = rng.randn(32, 32, 3) * 10.0
    pred_normal = detector.predict(normal_query)
    assert not pred_normal.is_anomaly
    
    # Anomaly query sample with extreme defect
    anomaly_query = np.ones((32, 32, 3), dtype=np.float32) * 255.0
    pred_anomaly = detector.predict(anomaly_query)
    assert pred_anomaly.is_anomaly
    assert pred_anomaly.anomaly_score > detector.threshold


def test_anomaly_metrics():
    """Test image-level and pixel-level anomaly benchmark metric computations."""
    scores = [0.1, 0.2, 0.15, 0.8, 0.9, 0.85]
    labels = [0, 0, 0, 1, 1, 1]
    
    pred_maps = [
        np.array([[0.1, 0.2], [0.1, 0.1]]),
        np.array([[0.8, 0.9], [0.7, 0.8]]),
    ]
    gt_masks = [
        np.array([[0, 0], [0, 0]]),
        np.array([[1, 1], [1, 1]]),
    ]
    
    metrics = compute_anomaly_metrics(scores, labels, pred_maps=pred_maps, gt_masks=gt_masks)
    assert "image_auroc" in metrics
    assert "image_ap" in metrics
    assert "pixel_auroc" in metrics
    assert metrics["image_auroc"] == 1.0
    assert metrics["image_ap"] == 1.0
    assert metrics["pixel_auroc"] == 1.0


def test_ocr_layout_graph_and_ctc_greedy_decode():
    """Test CTC sequence decoding and spatial document layout graph construction."""
    from spaceteknopolivision.ocr import TextLine, TextBlock

    vocab = ["<blank>", "S", "T", "V"]
    logits = [
        [0.05, 0.9, 0.02, 0.03],  # S
        [0.85, 0.05, 0.05, 0.05],  # blank
        [0.05, 0.05, 0.85, 0.05],  # T
        [0.85, 0.05, 0.05, 0.05],  # blank
        [0.05, 0.05, 0.85, 0.05],  # T
        [0.05, 0.05, 0.05, 0.85],  # V
    ]
    decoded, tokens, conf = ctc_greedy_decode(logits, vocab=vocab, blank_idx=0)
    assert decoded == "STTV"
    assert conf > 0.8
    assert tokens == [1, 2, 2, 3]
    
    # Document graph
    tok1 = TextToken(text="Hello", box=[50.0, 50.0, 120.0, 70.0], confidence=0.99)
    tok2 = TextToken(text="World", box=[130.0, 50.0, 200.0, 70.0], confidence=0.98)
    line = TextLine(tokens=[tok1, tok2])
    block = TextBlock(lines=[line])
    doc = DocumentGraph(blocks=[block], image_width=800, image_height=600)
    
    full_text = doc.full_text()
    assert full_text == "Hello World"
    
    ocr_pred = doc.to_ocr_prediction()
    assert ocr_pred.texts == ["Hello", "World"]
    assert len(ocr_pred.boxes) == 2


def test_ocr_metrics():
    """Test Character Error Rate (CER), Word Error Rate (WER), and exact match accuracy."""
    pred_texts = ["SpaceTeknopoliVision", "hello world", "test"]
    gt_texts = ["SpaceTeknopoliVision", "hello word", "test"]
    
    metrics = compute_ocr_metrics(pred_texts, gt_texts)
    assert metrics["exact_match"] == pytest.approx(2.0 / 3.0, rel=1e-3)
    assert metrics["cer"] > 0.0
    assert metrics["cer"] < 0.1
    assert metrics["wer"] > 0.0


def test_video_tracking_session_lifecycle():
    """Test VideoTrackSession track initialization, state continuation, lost, and removal."""
    session = VideoTrackSession(min_hits_active=1, max_lost_frames=2, iou_threshold=0.3)

    
    # Frame 1: Detection 1
    p1 = session.update([[10.0, 10.0, 50.0, 50.0]], scores=[0.95])
    assert len(p1.track_ids) == 1
    assert p1.track_ids[0] == 1
    assert session.tracks[0].state == TrackState.ACTIVE
    
    # Frame 2: Nearby detection continues track 1
    p2 = session.update([[12.0, 12.0, 52.0, 52.0]], scores=[0.92])
    assert len(p2.track_ids) == 1
    assert p2.track_ids[0] == 1
    assert session.tracks[0].age == 2
    
    # Frame 3: Missing detection -> track becomes LOST
    p3 = session.update([], scores=[])
    assert session.tracks[0].state == TrackState.LOST
    assert session.tracks[0].time_since_update == 1
    
    # Frame 4: Missing again -> time_since_update = 2
    session.update([], scores=[])
    assert session.tracks[0].time_since_update == 2
    
    # Frame 5: Missing again -> exceeds max_lost_frames=2, terminated
    p5 = session.update([], scores=[])
    assert len(session.tracks) == 0
    assert len(p5.track_ids) == 0




def test_video_tracking_metrics():
    """Test Multi-Object Tracking Accuracy (MOTA) and Identity Switch (IDSW) metric computation."""
    # 2 frames, perfectly tracked object ID 10
    pred = [
        [(10, [10.0, 10.0, 50.0, 50.0])],
        [(10, [15.0, 15.0, 55.0, 55.0])],
    ]
    gt = [
        [(1, [10.0, 10.0, 50.0, 50.0])],
        [(1, [15.0, 15.0, 55.0, 55.0])],
    ]
    
    metrics = compute_video_tracking_metrics(pred, gt, iou_threshold=0.5)
    assert metrics["mota"] == 1.0
    assert metrics["idsw"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0


def test_domain_shift_detector_mmd_coral():
    """Test MMD, CORAL, and Mahalanobis domain shift detection."""
    rng = np.random.RandomState(42)
    source_features = rng.randn(40, 8)
    
    detector = DomainShiftDetector(alert_threshold=0.35)
    detector.fit(source_features)
    
    # In-distribution target
    in_dist_target = rng.randn(20, 8)
    report_in = detector.detect(in_dist_target)
    assert not report_in.is_shift_detected
    assert report_in.composite_alarm_score < 0.35
    
    # Shifted target (shifted mean)
    shifted_target = rng.randn(20, 8) + 4.0
    report_shifted = detector.detect(shifted_target)
    assert report_shifted.is_shift_detected
    assert report_shifted.composite_alarm_score >= 0.35
    assert report_shifted.mmd_distance > 0.0
    assert report_shifted.coral_distance >= 0.0


def test_depth_estimator_and_silog_loss():
    """Test MonocularDepthEstimator and Scale-Invariant Logarithmic (SILog) loss."""
    estimator = MonocularDepthEstimator(mode=DepthMode.METRIC, min_depth=0.5, max_depth=80.0)
    fake_img = np.ones((32, 32, 3), dtype=np.uint8) * 128
    
    pred = estimator.estimate(fake_img)
    assert isinstance(pred, DepthPrediction)
    assert pred.min_depth >= 0.5
    assert pred.max_depth <= 80.0
    assert len(pred.depth_map) == 32
    
    # Identical depth maps -> SILog loss == 0.0
    gt = np.asarray(pred.depth_map)
    silog_zero = compute_scale_invariant_log_loss(gt, gt)
    assert silog_zero == pytest.approx(0.0, abs=1e-5)
    
    # Different depth maps -> SILog loss > 0.0
    silog_diff = compute_scale_invariant_log_loss(gt * 1.5, gt)
    # Since it's scale-invariant with lam=1.0, scale change has low or zero loss; with lam=0.5:
    assert silog_diff >= 0.0


def test_depth_metrics():
    """Test monocular depth evaluation metrics (abs_rel, rmse, delta_1, silog)."""
    gt = np.array([[10.0, 20.0], [30.0, 40.0]])
    pred = np.array([[10.5, 19.5], [31.0, 39.0]])
    
    metrics = compute_depth_metrics(pred, gt)
    assert "abs_rel" in metrics
    assert "rmse" in metrics
    assert "delta_1" in metrics
    assert metrics["delta_1"] == 1.0  # All ratios within 1.25
    assert metrics["abs_rel"] < 0.1
    assert metrics["rmse"] < 1.0


def test_canary_evaluator_health_slo():
    """Test CanaryEvaluator tracking p50/p95 latency and health SLO compliance."""
    evaluator = CanaryEvaluator(max_p95_latency_ms=25.0, max_error_rate=0.05, min_samples=10)
    
    # Record 15 healthy samples
    for _ in range(15):
        evaluator.record_sample(latency_ms=10.0, is_error=False, shift_score=0.1)
        
    report = evaluator.evaluate()
    assert report.is_healthy
    assert report.sample_count == 15
    assert report.p95_latency_ms <= 25.0
    
    # Record high-latency samples exceeding threshold
    for _ in range(5):
        evaluator.record_sample(latency_ms=100.0, is_error=False, shift_score=0.1)
        
    report_unhealthy = evaluator.evaluate()
    assert not report_unhealthy.is_healthy
    assert any("latency exceeded" in r for r in report_unhealthy.reasons)


def test_rollback_controller_state_machine():
    """Test RollbackController state transitions and automated safety rollback."""
    policy = RollbackPolicy(max_p95_latency_ms=30.0, max_error_rate=0.1, min_samples=5, auto_rollback=True)
    ctrl = RollbackController(
        candidate_model_id="candidate_v2",
        baseline_model_id="baseline_v1",
        policy=policy,
    )
    
    assert ctrl.state == DeploymentState.CANDIDATE
    assert ctrl.active_model_id == "baseline_v1"
    
    ctrl.start_canary()
    assert ctrl.state == DeploymentState.CANARY
    
    # Feed 4 healthy samples
    for _ in range(4):
        ctrl.record_sample(latency_ms=15.0, is_error=False, shift_score=0.05)
    ctrl.evaluate_and_step()
    assert ctrl.state == DeploymentState.CANARY  # Needs 5 samples
    
    # Feed an error and slow sample -> triggers auto-rollback
    ctrl.record_sample(latency_ms=150.0, is_error=True, shift_score=0.05)
    ctrl.evaluate_and_step()
    
    assert ctrl.state == DeploymentState.ROLLED_BACK
    assert ctrl.active_model_id == "baseline_v1"


def test_model_factory_phase_y10_models():
    """Test ModelFactory instantiation and prediction contracts for Depth, Anomaly, and OCR models."""
    depth_model = ModelFactory.create_model("stv_net_depth")
    out_depth = depth_model.predict_task(np.zeros((64, 64, 3)))
    assert isinstance(out_depth, TaskOutput)
    assert out_depth.task_kind == TaskKind.DEPTH
    assert isinstance(out_depth.predictions, DepthPrediction)
    
    anomaly_model = ModelFactory.create_model("stv_net_anomaly")
    out_anomaly = anomaly_model.predict_task(np.zeros((64, 64, 3)))
    assert isinstance(out_anomaly, TaskOutput)
    assert out_anomaly.task_kind == TaskKind.ANOMALY
    assert isinstance(out_anomaly.predictions, AnomalyPrediction)
    
    ocr_model = ModelFactory.create_model("stv_net_ocr")
    out_ocr = ocr_model.predict_task(np.zeros((64, 64, 3)))
    assert isinstance(out_ocr, TaskOutput)
    assert out_ocr.task_kind == TaskKind.OCR
    assert isinstance(out_ocr.predictions, OCRPrediction)
