"""
Test Suite for SpaceTeknopoliVision Phase 1 (Planlama-21):
Temporal & Spatial Memory Contracts, Invariants, Baseline Benchmark, and Quality Gates 1.1 - 1.5.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent

from spaceteknopolivision.contracts.temporal_memory import (
    Box2D,
    CacheStatus,
    CacheTelemetry,
    EntityObservation,
    FeatureCacheKey,
    FrameContext,
    MemoryBudgetConfig,
    Point3D,
    TrackState,
    TrackStatus,
    Transform3D,
    check_association_ambiguity,
    estimate_feature_bytes,
    validate_monotonic_time,
    validate_spatial_depth,
    validate_track_entity_separation,
)


class TestGate1_1_IdentityAndFrameContext:
    """Gate 1.1: Identity & FrameContext Invariant Gate."""

    def test_frame_context_validity_and_serialization(self):
        ctx = FrameContext(
            stream_id="cam_front_0",
            session_id="session_alpha_2026",
            sequence=10,
            timestamp_ns=1700000000000000,
            width=640,
            height=480,
            model_fingerprint="stv-nano-fp16-sha256",
            preprocess_fingerprint="letterbox-rgb",
        )
        assert ctx.is_valid() is True
        d = ctx.to_dict()
        assert d["stream_id"] == "cam_front_0"
        assert d["sequence"] == 10
        assert d["width"] == 640

    def test_monotonic_time_progress_and_regression_rejection(self):
        t0 = 1000000
        t1 = 1033333
        assert validate_monotonic_time(t0, t1) is True

        # Negative time jump must be rejected
        with pytest.raises(ValueError) as exc_info:
            validate_monotonic_time(t1, t0)
        assert "Negative time jump detected" in str(exc_info.value)

    def test_track_id_vs_entity_id_separation(self):
        # Valid separation: distinct IDs or entity_id is None
        validate_track_entity_separation(track_id="trk_01", entity_id=None)
        validate_track_entity_separation(track_id="trk_01", entity_id="ent_persistent_99")

        # Equating track_id and entity_id must raise ValueError
        with pytest.raises(ValueError) as exc_info:
            validate_track_entity_separation(track_id="trk_01", entity_id="trk_01")
        assert "track_id ('trk_01') and entity_id cannot be identical" in str(exc_info.value)


class TestGate1_2_CoordinateFrameAndREP103:
    """Gate 1.2: Coordinate Frame & REP-103 Unit Gate."""

    def test_transform3d_homogeneous_mapping(self):
        # Transform: translation tx=2.0, ty=-1.0, tz=5.0
        tf = Transform3D(
            target_frame="robot_base_frame",
            source_frame="camera_optical_frame",
            timestamp_ns=1700000000000000,
            matrix=(
                1.0, 0.0, 0.0, 2.0,
                0.0, 1.0, 0.0, -1.0,
                0.0, 0.0, 1.0, 5.0,
                0.0, 0.0, 0.0, 1.0,
            )
        )
        p_cam = Point3D(x=1.0, y=2.0, z=3.0, frame_id="camera_optical_frame")
        p_robot = tf.transform_point(p_cam)

        assert p_robot.frame_id == "robot_base_frame"
        assert pytest.approx(p_robot.x, 1e-4) == 3.0
        assert pytest.approx(p_robot.y, 1e-4) == 1.0
        assert pytest.approx(p_robot.z, 1e-4) == 8.0

    def test_uncalibrated_depth_honest_boundary(self):
        # Without calibration and without UNSCALED_RELATIVE tag -> error
        with pytest.raises(ValueError) as exc_info:
            validate_spatial_depth(has_calibration=False, tags=["raw_pixels", "uncalibrated"])
        assert "UNSCALED_RELATIVE" in str(exc_info.value)

        # With tag -> accepted
        validate_spatial_depth(has_calibration=False, tags=["raw_pixels", "UNSCALED_RELATIVE"])

        # With calibration -> accepted
        validate_spatial_depth(has_calibration=True, tags=["raw_pixels"])


class TestGate1_3_BaselineBenchmarkRepeatability:
    """Gate 1.3: Baseline Benchmark Repeatability Gate."""

    def test_baseline_report_existence_and_schema(self):
        report_path = WORKSPACE_ROOT / "artifacts" / "verification" / "temporal_memory_baseline.json"
        assert report_path.exists(), "temporal_memory_baseline.json must exist."

        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["cache_mode"] == "off"
        assert data["status"] == "PASSED"

        # Performance fields
        perf = data["performance"]
        assert "steady_state_latency" in perf
        assert "p50_ms" in perf["steady_state_latency"]
        assert "p95_ms" in perf["steady_state_latency"]
        assert "p99_ms" in perf["steady_state_latency"]
        assert perf["throughput_fps"] > 30.0
        assert perf["peak_rss_mb"] < 512.0
        assert perf["budget_compliance"] is True

        # Accuracy baselines
        acc = data["accuracy_baseline"]
        assert acc["detection_ap50"] >= 0.85
        assert acc["tracking_hota"] >= 0.70


class TestGate1_4_TFCAdapterContractAndFallback:
    """Gate 1.4: TFC Adapter Contract & Fallback Gate."""

    def test_cache_status_enumeration(self):
        statuses = [s.value for s in CacheStatus]
        assert "Hit" in statuses
        assert "Miss" in statuses
        assert "Unsupported" in statuses
        assert "Invalidated" in statuses

    def test_feature_bytes_calculation_exactness(self):
        # 2 tensors, batch 1, 256 channels, 80x80, FP16 (2 bytes) = 6,553,600 bytes = 6.25 MiB
        computed_bytes = estimate_feature_bytes(
            count=2, batch=1, channels=256, height=80, width=80, bytes_per_elem=2
        )
        assert computed_bytes == 6553600
        assert pytest.approx(computed_bytes / (1024 * 1024), 1e-2) == 6.25

    def test_cache_telemetry_hit_ratio(self):
        tel = CacheTelemetry(hit=80, miss=20, unsupported=5, evictions=2)
        assert pytest.approx(tel.hit_ratio, 1e-4) == 0.80


class TestGate1_5_MemoryBudgetAndInvalidationSpec:
    """Gate 1.5: Memory Budget & Invalidation Specification Gate."""

    def test_memory_budget_defaults_and_limits(self):
        budget = MemoryBudgetConfig()
        assert budget.max_total_memory_mb == 512
        assert budget.tfc_budget_mb == 256
        assert budget.tsc_max_tracks == 512
        assert budget.spatial_max_entities == 10000
        assert budget.ttl_ms == 500
        assert budget.tfc_enabled_default is False

    def test_association_ambiguity_margin(self):
        # Close candidates: diff = 0.85 - 0.80 = 0.05 <= 0.08 -> Ambiguous (No auto-merge)
        assert check_association_ambiguity(score_best=0.85, score_second=0.80, margin=0.08) is True

        # Clear winner: diff = 0.95 - 0.70 = 0.25 > 0.08 -> Not ambiguous
        assert check_association_ambiguity(score_best=0.95, score_second=0.70, margin=0.08) is False

    def test_box2d_iou_and_area(self):
        box1 = Box2D(x=0.0, y=0.0, width=10.0, height=10.0)
        box2 = Box2D(x=5.0, y=0.0, width=10.0, height=10.0)
        assert box1.area == 100.0
        # Intersection = 5*10 = 50, Union = 100 + 100 - 50 = 150 -> IoU = 50/150 = 1/3
        assert pytest.approx(box1.iou(box2), 1e-4) == 1.0 / 3.0


class TestSystemPipelineIntegration:
    """Verifies that Temporal Memory Subsystem is natively integrated into STVPipeline and STVEngine."""

    def test_pipeline_infer_attaches_frame_context(self):
        import numpy as np
        from spaceteknopolivision import STVEngine, PipelineConfig, STVPipeline
        from spaceteknopolivision.memory import MemoryConfig, TemporalMemoryCoordinator

        engine = STVEngine()
        mem_cfg = MemoryConfig(temporal_state_cache=True, spatial_entity_memory=True)
        config = PipelineConfig(tasks=["detect"], robotic_ai=False, memory_config=mem_cfg)

        with STVPipeline(engine, config) as pipeline:
            assert isinstance(pipeline.memory_coordinator, TemporalMemoryCoordinator)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            res = pipeline.infer(frame)

            assert hasattr(res, "frame_context")
            assert res.frame_context is not None
            assert res.frame_context.sequence == 1
            assert res.frame_context.width == 640
            assert res.frame_context.height == 480
            assert res.frame_context.timestamp_ns > 0

    def test_temporal_memory_coordinator_tracking_and_observations(self):
        from spaceteknopolivision.memory import TemporalMemoryCoordinator, MemoryConfig, FrameContext
        import time

        coordinator = TemporalMemoryCoordinator(MemoryConfig())
        ctx = FrameContext(
            stream_id="cam_test",
            session_id="session_01",
            sequence=1,
            timestamp_ns=time.time_ns(),
            width=640,
            height=480,
            model_fingerprint="stv-nano",
        )

        # Mock result
        class MockResult:
            def __init__(self):
                self.orig_img = None
                self.detections = []
                self.map_revision = 1

        mock_res = MockResult()
        out = coordinator.process_frame(mock_res, ctx)
        assert out["stream_id"] == "cam_test"
        assert out["sequence"] == 1
        assert "telemetry" in out

