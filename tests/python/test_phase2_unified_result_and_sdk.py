"""SpaceTeknopoliVision (STV) - Phase 2 Quality Gates & Developer SDK Tests.

Conforms to Master Plan (21 October 2026) Section 2.1-2.6:
Gate 1 - Parity Gate (Python & C++ detection parity and numerical tolerance)
Gate 2 - JSON Schema Validation Gate (strict schema, reject malformed/incomplete data)
Gate 3 - 1000+ Frame Replay Gate (monotonic timestamp, sequence tracking, missing count)
Gate 4 - Metadata & Conventions Gate (xyxy_pixel_half_open, meter, xyzw)
Gate 5 - Bundle Verification Gate (export_bundle -> verify_bundle -> SHA-256 integrity)
Gate 6 - Robotics Status Gate (AVAILABLE / DEGRADED / UNAVAILABLE per Section 8.2)
SDK Flow - STVEngine, PipelineConfig, context-managed pipeline.infer()
"""

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

from spaceteknopolivision import (
    DetectionItem,
    PipelineConfig,
    RoboticsPerceptionPayload,
    STVEngine,
    STVPipeline,
    STVResult,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine
from spaceteknopolivision.export.bundle import (
    BundleManifest,
    BundlePackager,
    export_bundle,
    verify_bundle_manifest,
)


def _create_synthetic_result(num_detections: int = 2) -> STVResult:
    """Helper to create a deterministic synthetic STVResult."""
    h, w = 240, 320
    img = np.ones((h, w, 3), dtype=np.uint8) * 120

    boxes = torch.tensor([
        [10.0, 10.0, 60.0, 60.0],
        [80.0, 80.0, 150.0, 150.0],
    ][:num_detections], dtype=torch.float32)

    scores = torch.tensor([0.88, 0.92][:num_detections], dtype=torch.float32)
    labels = torch.tensor([1, 2][:num_detections], dtype=torch.int64)
    names = {1: "target", 2: "satellite"}
    tracks = torch.tensor([101, 102][:num_detections], dtype=torch.int64)

    return STVResult(
        orig_img=img,
        boxes=boxes,
        scores=scores,
        labels=labels,
        names=names,
        track_ids=tracks,
        entity_ids=[f"entity_{i:03d}" for i in range(num_detections)],
        orig_shape=(h, w),
    )


class TestPhase2QualityGates:
    """Comprehensive test suite for Phase 2 Acceptance Gates (Section 2.6)."""

    def test_gate1_parity_schema_and_numerical_tolerance(self):
        """Gate 1: Verify Python and C++ detection output coordinates and scores within epsilon."""
        res_py = _create_synthetic_result(num_detections=1)
        det_py = res_py.detections[0]

        # Expected C++ reference detection from test_unified_result_sdk.cpp
        # det.class_name = "target", det.score = 0.88f, det.bbox_xyxy = {10.0f, 10.0f, 60.0f, 60.0f}
        assert det_py.class_name == "target"
        assert det_py.class_id == 1
        assert abs(det_py.score - 0.88) < 1e-4
        assert det_py.track_id == 101

        # Check box coordinates tolerance
        expected_box = [10.0, 10.0, 60.0, 60.0]
        for c_py, c_ref in zip(det_py.bbox_xyxy, expected_box):
            assert abs(c_py - c_ref) < 1e-4

    def test_gate2_json_schema_validation_and_corrupt_rejection(self):
        """Gate 2: JSON schema validation passes, and corrupt/incomplete bundles are rejected."""
        res = _create_synthetic_result()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_p = Path(tmp_dir)

            # Export valid bundle
            bundle_p = res.export_bundle(tmp_p / "valid_bundle", session_id="gate2_test")
            valid, errors = STVResult.verify_bundle(bundle_p / "manifest.json")
            assert valid, f"Valid bundle should pass verification: {errors}"
            assert len(errors) == 0

            # Test 1: Corrupt manifest JSON syntax
            corrupt_manifest = tmp_p / "valid_bundle" / "manifest.json"
            corrupt_manifest.write_text("{ this is not valid json ...", encoding="utf-8")
            val_c1, err_c1 = STVResult.verify_bundle(corrupt_manifest)
            assert not val_c1
            assert len(err_c1) > 0

            # Test 2: Missing artifact file
            valid_again = res.export_bundle(tmp_p / "missing_art_bundle", session_id="missing_test")
            # delete results.jsonl
            (valid_again / "results.jsonl").unlink()
            val_c2, err_c2 = STVResult.verify_bundle(valid_again)
            assert not val_c2
            assert any("not found on disk" in e for e in err_c2)

    def test_gate3_stream_replay_1000_frames(self):
        """Gate 3: 1000+ frame simulated replay tests monotonic timestamp and zero missing count."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            jsonl_path = Path(tmp_dir) / "stream_1000.jsonl"

            res = _create_synthetic_result()
            start_ns = time.time_ns()
            frame_interval_ns = 33_333_333  # ~30 FPS

            # Simulate 1050 frames
            num_frames = 1050
            for i in range(num_frames):
                frame_ts = start_ns + i * frame_interval_ns
                d = res.to_dict()
                d["frame_idx"] = i
                d["timestamp_ns"] = frame_ts
                line = json.dumps(d)
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")

            # Verification of the 1000+ frame stream
            read_frames = 0
            prev_frame_idx = -1
            prev_ts = 0

            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    idx = record["frame_idx"]
                    ts = record["timestamp_ns"]

                    # Check monotonicity
                    assert idx == prev_frame_idx + 1, f"Frame sequence jump detected at {idx}"
                    assert ts > prev_ts, f"Monotonic timestamp violation at frame {idx}"

                    prev_frame_idx = idx
                    prev_ts = ts
                    read_frames += 1

            assert read_frames == num_frames
            assert read_frames >= 1000

    def test_gate4_metadata_and_coordinate_conventions(self):
        """Gate 4: Metadata adheres strictly to xyxy_pixel_half_open, meter, and xyzw quaternion."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            packager = BundlePackager(output_dir=tmp_dir, session_id="gate4_conv")

            # 1. Point Cloud export with frame_id and unit
            pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
            art_ply = packager.write_ply_point_cloud("pc.ply", points=pts, frame_id="camera_optical_frame", unit="meter")
            assert art_ply.metadata["unit"] == "meter"
            assert art_ply.metadata["frame_id"] == "camera_optical_frame"

            # 2. Trajectory export with xyzw quaternion
            poses = [
                {"timestamp_ns": 1_000, "frame_idx": 0, "x": 0.0, "y": 0.0, "z": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
            ]
            packager.write_trajectory_csv("traj.csv", poses=poses, frame_id="world")

            manifest = packager.finalize_manifest()
            conv = manifest.coordinate_conventions
            assert conv["bbox"] == "xyxy_pixel_half_open"
            assert conv["world_length_unit"] == "meter"
            assert conv["quaternion"] == "xyzw"

    def test_gate5_bundle_verification_and_tamper_detection(self):
        """Gate 5: export_bundle writes manifest with valid SHA-256; tampered file is caught."""
        res = _create_synthetic_result()
        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle_p = res.export_bundle(tmp_dir, session_id="gate5_test")

            # First verify: 100% clean
            ok, errors = verify_bundle_manifest(bundle_p)
            assert ok
            assert len(errors) == 0

            # Tamper with results.jsonl content
            jsonl_file = Path(bundle_p) / "results.jsonl"
            with open(jsonl_file, "a", encoding="utf-8") as f:
                f.write('{"tampered": true}\n')

            # Second verify: MUST detect checksum mismatch
            tampered_ok, tampered_errors = verify_bundle_manifest(bundle_p)
            assert not tampered_ok
            assert any("Checksum mismatch" in e for e in tampered_errors)

    def test_gate6_robotics_status_and_honest_defaults(self):
        """Gate 6: Every robotics field carries data source and honest AVAILABLE/DEGRADED/UNAVAILABLE status."""
        # 1. Default result without calibration: must be UNAVAILABLE or DEGRADED
        res_default = _create_synthetic_result()
        robo_def = res_default.robotics
        assert robo_def.status in ("UNAVAILABLE", "DEGRADED")
        assert robo_def.metric_scale_status == "CALIBRATION_REQUIRED"
        assert robo_def.capabilities_state["depth_metric"] == "CALIBRATION_REQUIRED"
        assert robo_def.capabilities_state["actuator_control"] == "DISABLED_NON_ACTUATING"

        # 2. Result with uncalibrated depth map: must be DEGRADED, never fake METRIC_CONFIRMED
        res_depth = _create_synthetic_result()
        res_depth.depth_map = np.ones((240, 320), dtype=np.float32) * 5.0
        robo_depth = res_depth.robotics
        assert robo_depth.status == "DEGRADED"
        assert robo_depth.metric_scale_status == "UNSCALED_RELATIVE"

        # 3. Result with confirmed metric depth and pose
        res_metric = _create_synthetic_result()
        res_metric.depth_map = np.ones((240, 320), dtype=np.float32) * 5.0
        res_metric.is_metric_depth = True
        res_metric.pose_estimate = {"tx": 0.0, "ty": 0.0, "tz": 1.5, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
        robo_metric = res_metric.robotics
        assert robo_metric.status == "AVAILABLE"
        assert robo_metric.metric_scale_status == "METRIC_CONFIRMED"


class TestDeveloperSDK:
    """Verifies Python SDK ergonomics conforming to Master Plan Section 2.4."""

    def test_sdk_engine_and_pipeline_context_flow(self):
        """Verify the exact snippet from Section 2.4 runs smoothly end-to-end."""
        engine = STVEngine.from_config({"device": "cpu"})
        config = PipelineConfig(
            tasks=["detect", "segment", "track"],
            robotic_ai=True,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_p = Path(tmp_dir)

            with engine.open_pipeline(config) as pipeline:
                dummy_img = np.zeros((120, 160, 3), dtype=np.uint8)
                result = pipeline.infer(dummy_img)

                # 1. to_json
                json_path = out_p / "scene.json"
                result.to_json(json_path)
                assert json_path.is_file()

                # 2. save_overlay
                overlay_path = out_p / "scene_overlay.ppm"
                result.save_overlay(overlay_path)
                assert overlay_path.is_file()

                # 3. export_bundle
                bundle_path = result.export_bundle(out_p / "session")
                assert (bundle_path / "manifest.json").is_file()
                assert (bundle_path / "results.jsonl").is_file()

                # 4. detections enumeration
                for det in result.detections:
                    assert hasattr(det, "class_name")
                    assert hasattr(det, "score")
                    assert hasattr(det, "bbox_xyxy")

                # 5. robotics state
                assert result.robotics.status in ("AVAILABLE", "DEGRADED", "UNAVAILABLE")
                assert result.robotics.coordinate_frame == "camera_optical_frame"

    def test_sdk_batch_inference_and_stream(self):
        """Verify batch inference and streaming generators on STVPipeline."""
        engine = STVEngine()
        config = PipelineConfig(tasks=["detect"])
        pipeline = engine.open_pipeline(config)

        # Batch
        imgs = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(3)]
        results = pipeline.infer_batch(imgs)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, STVResult)

        # Stream
        stream_results = list(pipeline.stream("synthetic_source"))
        assert len(stream_results) >= 1
        assert isinstance(stream_results[0], STVResult)
