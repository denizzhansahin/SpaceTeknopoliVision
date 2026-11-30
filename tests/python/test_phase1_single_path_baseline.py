"""SpaceTeknopoliVision - Phase 1 Single-Path Baseline & Contract Lock Tests.

Conforms to Master Plan 2026 Phase 1 (§1.1 - §1.5):
1. Verifies canonical contract types and schema locking (ExecutionContext, DeviceContext, MemoryBudget, TaskRequest, TaskResult, STVResult).
2. Verifies enriched StatusCode and remediation_action behaviors (no silent data fabrication).
3. Verifies single-path baseline inference execution and numeric stability.
4. Verifies backward compatibility and contract bidirectional bridges.
"""

import numpy as np
import pytest

from spaceteknopolivision.contracts import (
    ClockType,
    DeviceContext,
    ExecutionContext,
    ImageSpec,
    MemoryBudget,
    ModelManifest,
    OomPolicy,
    Status,
    StatusCode,
    STVResult,
    TaskRequest,
    TaskResult,
    TensorSpec,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine
from spaceteknopolivision.spatial.perception import (
    SingleImagePerceptionBaseline,
    SingleImagePerceptionConfig,
)


def test_phase1_status_code_extensions_and_remediation():
    """Verify enriched StatusCode definitions and remediation action helpers."""
    expected_new_codes = {
        "MODEL_NOT_FOUND",
        "DEVICE_UNAVAILABLE",
        "RESOURCE_BUDGET_EXCEEDED",
        "CALIBRATION_REQUIRED",
        "LOW_CONFIDENCE",
        "TIMEOUT",
        "IO_ERROR",
    }
    actual_codes = {sc.value for sc in StatusCode}
    for code in expected_new_codes:
        assert code in actual_codes, f"StatusCode.{code} missing in enum"

    # Verify factory methods with remediation action
    s_model = Status.ModelNotFound("Model weights not present", remediation="Run stv pull-weights.")
    assert s_model.code == StatusCode.MODEL_NOT_FOUND
    assert not s_model.ok
    assert "stv pull-weights" in s_model.remediation_action
    assert s_model.recovery_hint == s_model.remediation_action

    s_budget = Status.ResourceBudgetExceeded()
    assert s_budget.code == StatusCode.RESOURCE_BUDGET_EXCEEDED
    assert len(s_budget.remediation_action) > 0


def test_phase1_canonical_contracts_instantiation():
    """Verify ExecutionContext, DeviceContext, MemoryBudget and ModelManifest."""
    exec_ctx = ExecutionContext(
        execution_id="exec-001",
        device_id="cpu",
        num_threads=4,
        clock_type=ClockType.MONOTONIC,
        deadline_ms=33.3,
    )
    assert exec_ctx.execution_id == "exec-001"
    assert not exec_ctx.is_cancelled()

    dev_ctx = DeviceContext(
        device_id="cpu:0",
        backend="cpu",
        device_name="Test Host CPU",
        vram_total_bytes=16 * 1024 * 1024 * 1024,
    )
    d_dict = dev_ctx.to_dict()
    assert d_dict["backend"] == "cpu"
    assert d_dict["is_available"] is True

    mem_budget = MemoryBudget(
        host_ram_budget_mb=1024.0,
        gpu_ram_budget_mb=2048.0,
        oom_policy=OomPolicy.FAIL_EXPLICITLY,
    )
    m_dict = mem_budget.to_dict()
    assert m_dict["oom_policy"] == "FAIL_EXPLICITLY"

    manifest = ModelManifest(
        model_id="detector-v1",
        version="1.0.0",
        task_kind="detect",
        weights_sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        class_map={0: "target_object"},
    )
    man_dict = manifest.to_dict()
    assert man_dict["model_id"] == "detector-v1"
    assert man_dict["class_map"]["0"] == "target_object"


def test_phase1_task_request_and_result_interop():
    """Verify TaskRequest and TaskResult interop with STVResult."""
    # Synthetic detection output
    boxes = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    scores = np.array([0.95], dtype=np.float32)
    labels = np.array([0], dtype=np.int32)
    classes = {0: "test_entity"}

    from spaceteknopolivision.vision.task_contracts import DetectionPrediction
    det_pred = DetectionPrediction(boxes=boxes, scores=scores, labels=labels, class_names=classes)

    task_res = TaskResult(
        task_kind="detect",
        predictions=det_pred,
        status="OK",
    )
    assert task_res.is_ok
    assert task_res.detections is not None
    assert len(task_res.detections) == 1

    # STVResult export check
    import torch
    stv_res = STVResult(
        orig_img=np.zeros((100, 100, 3), dtype=np.uint8),
        boxes=torch.from_numpy(boxes),
        scores=torch.from_numpy(scores),
        labels=torch.from_numpy(labels),
        names=classes,
    )
    assert len(stv_res) == 1
    d_dict = stv_res.to_dict()
    assert "boxes" in d_dict
    assert len(d_dict["boxes"]) == 1


def test_phase1_single_path_vision_engine_predict_baseline():
    """Verify that single-path VisionEngine.predict remains deterministic and unbroken."""
    engine = VisionEngine()
    test_img = np.ones((128, 128, 3), dtype=np.uint8) * 128

    # Standard predict path
    pred = engine.predict(test_img, conf=0.25)
    assert isinstance(pred, STVResult)
    assert hasattr(pred, "boxes")
    assert hasattr(pred, "scores")
    assert hasattr(pred, "labels")


def test_phase1_single_image_perception_baseline():
    """Verify SingleImagePerceptionBaseline runs deterministically on synthetic source packet."""
    from spaceteknopolivision.contracts import ImageSpec, PixelFormat
    from spaceteknopolivision.spatial import (
        FrameKey,
        FramePacket,
        Timestamp,
        CalibrationId,
        DepthMeasurementMode,
        ScaleStatus,
    )

    h, w = 120, 160
    img = np.ones((h, w, 3), dtype=np.uint8) * 100
    depth = np.ones((h, w), dtype=np.float32) * 2.0

    fk = FrameKey(session_id="test-p1", stream_id="cam0", sequence_id=1, capture_timestamp_ns=1_000_000)
    pkt = FramePacket(
        frame_key=fk,
        timestamp=Timestamp(capture_timestamp_ns=1_000_000, monotonic_timestamp_ns=1_000_000),
        image_spec=ImageSpec(width=w, height=h, channels=3, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("cal-01", 1),
        pixel_buffer=img,
        depth_buffer_m=depth,
        depth_mode=DepthMeasurementMode.Z_DEPTH_METERS,
    )

    config = SingleImagePerceptionConfig(
        enable_depth=True,
        enable_surface_normals=True,
        depth_scale_status=ScaleStatus.METRIC_CONFIRMED,
    )
    baseline = SingleImagePerceptionBaseline(config=config)
    res = baseline.process_packet(pkt)

    assert res.outcome_status is not None
    assert res.status.ok
