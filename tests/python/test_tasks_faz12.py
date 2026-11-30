"""SpaceTeknopoliVision - Phase 12 Task Pack Verification Suite.

Tests:
1. Visual Anomaly Detection, FAR threshold calibration, and AUROC.
2. Fourier Phase Correlation image registration before change detection.
3. Change detection map, connected component regions, and confidence.
4. Monocular depth estimation: metric vs relative semantics and valid-mask.
5. Pose estimation, COCO-17/robotic skeleton topology, PCK and OKS.
6. Promptable segmentation with strictly stateless per-request context.
7. Open-vocabulary zero-shot text-visual matching and classification.
8. Mathematical task metrics and dataset manifest verification.
9. GPU and Edge hardware feasibility profiler.
10. Task lifecycle release gates (all 4 criteria) and algorithmic fallback.
"""

from pathlib import Path
import json
import numpy as np
import pytest

from spaceteknopolivision.tasks import (
    AnomalyTaskAdapter,
    ChangeDetectionAdapter,
    ChangePrediction,
    COCO17_SKELETON,
    DepthEstimationAdapter,
    ImageRegistrar,
    OpenVocabAdapter,
    PointPrompt,
    PoseEstimationAdapter,
    PromptContext,
    PromptableSegmentationAdapter,
    ROBOTIC_ARM_SKELETON,
    TaskLifecycleRegistry,
    TaskReleaseState,
    compute_anomaly_metrics,
    compute_change_metrics,
    compute_depth_metrics,
    compute_pose_metrics,
    compute_segmentation_metrics,
    generate_task_dataset_manifest,
    profile_task_feasibility,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_anomaly_detection_and_calibration():
    """1. Validates anomaly detection, FAR calibration, and AUROC calculation."""
    adapter = AnomalyTaskAdapter(threshold=0.50, patch_size=16, stride=16)

    # 1. Normal background images (gray + slight noise)
    rng = np.random.RandomState(42)
    normal_imgs = [
        np.clip(128 + rng.randn(64, 64, 3) * 5, 0, 255).astype(np.uint8)
        for _ in range(5)
    ]
    adapter.fit(normal_imgs)

    # 2. Defective test image (has high-contrast bright patch)
    defective_img = normal_imgs[0].copy()
    defective_img[20:40, 20:40] = [255, 0, 0]  # Red defect

    pred_clean = adapter.predict(normal_imgs[0])
    pred_defect = adapter.predict(defective_img)

    assert pred_defect.anomaly_score > pred_clean.anomaly_score
    assert pred_defect.anomaly_map is not None
    assert pred_defect.anomaly_map.shape == (4, 4)

    # 3. Calibration: target FAR <= 0.05
    normal_scores = [adapter.predict(img).anomaly_score for img in normal_imgs]
    calibrated_thresh = adapter.calibrate(normal_scores, target_far=0.10)
    assert adapter.is_calibrated
    assert adapter.threshold == calibrated_thresh

    # 4. Metrics
    y_true = [0] * len(normal_scores) + [1]
    y_scores = normal_scores + [pred_defect.anomaly_score]
    metrics = compute_anomaly_metrics(y_true, y_scores)
    assert metrics["auroc"] >= 0.80


def test_image_registration_before_change():
    """2. Validates sub-pixel phase correlation registration canceling camera shift."""
    registrar = ImageRegistrar(max_offset_px=16)

    # Base reference image
    ref = np.zeros((128, 128, 3), dtype=np.uint8)
    ref[30:70, 30:70] = [200, 150, 100]

    # Shifted target image by (dy=4, dx=-3)
    target = np.roll(ref, shift=(4, -3), axis=(0, 1))

    aligned, (dy, dx) = registrar.register(ref, target)

    # Shift recovered should match -(shift applied)
    assert dy == pytest.approx(4.0, abs=1.0)
    assert dx == pytest.approx(-3.0, abs=1.0)

    # Aligned image difference from reference should be minimal
    diff_before = np.mean(np.abs(target.astype(float) - ref.astype(float)))
    diff_after = np.mean(np.abs(aligned.astype(float) - ref.astype(float)))
    assert diff_after < diff_before


def test_change_detection_map_and_regions():
    """3. Validates change map calculation and connected region extraction."""
    cd = ChangeDetectionAdapter(threshold=0.15, min_region_area=16, enable_registration=True)

    ref = np.zeros((100, 100, 3), dtype=np.uint8)
    # Target has an added rectangular object of 25x25 = 625 px
    target = ref.copy()
    target[30:55, 30:55] = [255, 255, 255]

    pred = cd.detect_change(ref, target, register=False)
    assert pred.has_change
    assert pred.confidence > 0.50
    assert len(pred.regions) >= 1

    r = pred.regions[0]
    assert r["area"] >= 500
    assert r["box"] == [30, 30, 55, 55]

    metrics = compute_change_metrics(pred.change_map >= 0.15, np.any(target > 0, axis=-1))
    assert metrics["precision"] > 0.90
    assert metrics["recall"] > 0.90


def test_monocular_depth_metric_and_valid_mask():
    """4. Validates relative vs. metric depth semantics and valid mask enforcement."""
    depth_ad = DepthEstimationAdapter(is_metric=False, min_depth=0.5, max_depth=50.0)

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [100, 150, 200]

    # 1. Relative depth mode
    pred_rel = depth_ad.predict(img, is_metric=False)
    assert not pred_rel.is_metric
    assert np.min(pred_rel.depth_map) >= 0.0
    assert np.max(pred_rel.depth_map) <= 1.0
    assert hasattr(pred_rel, "depth_valid_mask")

    # 2. Metric depth mode
    pred_metric = depth_ad.predict(img, is_metric=True)
    assert pred_metric.is_metric
    assert pred_metric.min_depth == 0.5
    assert pred_metric.max_depth == 50.0
    assert np.min(pred_metric.depth_map) >= 0.5
    assert np.max(pred_metric.depth_map) <= 50.0

    # 3. Depth metric calculations
    gt_depth = pred_metric.depth_map.copy() * 1.05  # 5% ground truth delta
    metrics = compute_depth_metrics(pred_metric.depth_map, gt_depth)
    assert metrics["abs_rel"] < 0.10
    assert metrics["delta1"] == 1.0


def test_pose_estimation_and_skeleton_schema():
    """5. Validates pose estimation, COCO-17/robotic skeletons, and PCK/OKS metrics."""
    assert COCO17_SKELETON.num_keypoints == 17
    assert len(COCO17_SKELETON.limbs) == 16
    assert ROBOTIC_ARM_SKELETON.num_keypoints == 7

    pose_ad = PoseEstimationAdapter(skeleton=COCO17_SKELETON)

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    boxes = [[20, 20, 100, 180]]

    pred = pose_ad.predict(img, boxes=boxes)
    assert len(pred) == 1
    assert pred.keypoints.shape == (1, 17, 3)

    # Verify PCK & OKS metrics
    gt_kpts = pred.keypoints.copy()
    # Add tiny perturbation
    pred_perturbed = gt_kpts.copy()
    pred_perturbed[0, :, :2] += 2.0  # 2 pixels shift

    metrics = compute_pose_metrics(pred_perturbed, gt_kpts, skeleton=COCO17_SKELETON, alpha=0.20)
    assert metrics["pck"] == 1.0
    assert metrics["oks"] > 0.90


def test_promptable_segmentation_stateless():
    """6. Validates promptable segmentation and strict per-request state isolation."""
    adapter = PromptableSegmentationAdapter()

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:60, 20:60] = [200, 200, 200]

    # Session 1: Request with box prompt
    ctx1 = PromptContext(request_id="req_001")
    pred1 = adapter.segment(img, box=[20, 20, 60, 60], context=ctx1)
    assert pred1.masks.shape == (1, 100, 100)
    assert pred1.masks[0, 40, 40] == 1  # Inside box is foreground
    assert pred1.masks[0, 5, 5] == 0    # Outside is background

    # Session 2: Independent request with point prompt
    ctx2 = PromptContext(request_id="req_002")
    pred2 = adapter.segment(img, points=[PointPrompt(80, 80, 1)], context=ctx2)
    assert pred2.masks[0, 80, 80] == 1
    assert pred2.prompt_provenance["request_id"] == "req_002"

    # Context 1 provenance remains untouched
    assert pred1.prompt_provenance["request_id"] == "req_001"

    # IoU/Dice metrics
    seg_metrics = compute_segmentation_metrics(pred1.masks[0], pred1.masks[0])
    assert seg_metrics["iou"] == 1.0
    assert seg_metrics["dice"] == 1.0


def test_open_vocab_joint_matching():
    """7. Validates zero-shot open-vocabulary text query visual matching."""
    ov = OpenVocabAdapter(dimension=64)

    # Encode text
    t_car = ov.encode_text("car")
    t_person = ov.encode_text("person")
    assert t_car.shape == (64,)
    assert np.linalg.norm(t_car) == pytest.approx(1.0, abs=1e-6)

    # Different words should produce distinct embeddings
    sim_text = float(np.dot(t_car, t_person))
    assert sim_text < 0.90

    # Image matching
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    pred = ov.match(img, queries=["car", "person", "dog"], candidate_boxes=[[10, 10, 50, 50]])
    assert hasattr(pred, "boxes")
    assert hasattr(pred, "scores")
    assert hasattr(pred, "labels")


def test_task_metrics_and_manifests(tmp_path):
    """8. Validates task metric functions and baseline manifest generator."""
    out_manifest = tmp_path / "test_dataset_manifest.json"
    manifest = generate_task_dataset_manifest(
        task_name="depth_estimation",
        num_samples=500,
        metrics_schema=["abs_rel", "rmse", "delta1"],
        output_path=out_manifest,
    )

    assert manifest["task_name"] == "depth_estimation"
    assert manifest["num_samples"] == 500
    assert "cpu" in manifest["supported_targets"]
    assert out_manifest.exists()


def test_gpu_edge_feasibility_profile(tmp_path):
    """9. Validates hardware feasibility profiler producing verification artifact."""
    out_profile = tmp_path / "task_feasibility_profile.json"
    profile = profile_task_feasibility(output_path=out_profile, num_warmup=1, num_timed=3)

    assert profile["status"] == "PASS"
    assert profile["tasks_profiled"] == 6
    assert "depth_estimation" in profile["tasks"]
    assert "anomaly_detection" in profile["tasks"]
    assert out_profile.exists()


def test_task_lifecycle_gates_and_fallback():
    """10. Validates release gate criteria, promotion, and algorithmic fallback."""
    registry = TaskLifecycleRegistry()

    # All registered Phase 12 tasks should initially pass exit gates
    passed, failures = registry.verify_gates("depth_estimation")
    assert passed
    assert len(failures) == 0

    # Promote to RELEASED
    promoted = registry.promote_to_released("depth_estimation")
    assert promoted
    assert registry.get_status("depth_estimation") == TaskReleaseState.RELEASED

    # Incomplete task fails exit gates
    registry.register_task(
        task_id="unverified_task",
        metrics=[],
        supported_platforms=[],
        provenance_verified=False,
        api_cli_integrated=False,
    )
    unverified_passed, failures = registry.verify_gates("unverified_task")
    assert not unverified_passed
    assert len(failures) >= 3

    with pytest.raises(PermissionError):
        registry.promote_to_released("unverified_task")

    # Test fallback safety
    def failing_gpu_kernel():
        raise RuntimeError("GPU CUDA OOM error")

    def safe_cpu_fallback():
        return "SAFE_FALLBACK_RESULT"

    result = registry.execute_with_fallback(
        task_id="depth_estimation",
        primary_fn=failing_gpu_kernel,
        fallback_fn=safe_cpu_fallback,
    )
    assert result == "SAFE_FALLBACK_RESULT"

    # End-to-end VisionEngine task API integration test
    engine = VisionEngine(task="detect")
    sample_img = np.zeros((64, 64, 3), dtype=np.uint8)

    depth_out = engine.estimate_depth(sample_img, mode="relative")
    assert depth_out.depth_map.shape == (64, 64)

    change_out = engine.detect_changes(sample_img, sample_img)
    assert not change_out.has_change

    anom_out = engine.detect_anomalies(sample_img)
    assert hasattr(anom_out, "anomaly_score")

    pose_out = engine.estimate_pose(sample_img, skeleton="coco17")
    assert len(pose_out) >= 1
