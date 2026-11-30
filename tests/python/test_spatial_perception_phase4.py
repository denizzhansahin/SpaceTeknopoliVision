"""Planlama-19 Phase 4 — Single-Image Perception Baseline & Provenance Tests.

Covers:
  - SPAT-T006: Crop & preprocess inverse mapping (NET_INPUT_FRAME -> ORIGINAL_IMAGE_FRAME)
               for boxes and masks under letterbox + resize, with border-touch diagnostics.
  - SPAT-T007: Single-image pipeline output schema & status semantics:
               * OK_WITH_DETECTIONS
               * NO_DETECTIONS (empty / featureless scene)
               * UNKNOWN_PROPOSALS_ONLY (below known threshold but above proposal floor)
               * Scale-status gate on 3D centroid (MetricConfirmed vs RelativeUnscaled)
  - Model & license provenance: PerceptionModelManifest validation, redistribution policy.
  - CLI & Python SDK parity: `stv session inspect-image` outputs the exact same typed
               `SingleImagePerceptionResult` schema and inspection overlay.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spaceteknopolivision.geometry3d.camera_model import CameraIntrinsics
from spaceteknopolivision.spatial import (
    CalibrationId,
    CameraModelContract,
    CoordinateFrameId,
    DepthMeasurementMode,
    DistortionModel,
    FrameKey,
    FramePacket,
    ModelManifestId,
    ObservationId,
    PerceptionCapabilityFlags,
    PerceptionModelManifest,
    PerceptionOutcomeStatus,
    PreprocessManifest,
    RegionObservation2D,
    ScaleStatus,
    SingleImagePerceptionBaseline,
    SingleImagePerceptionConfig,
    SingleImagePerceptionResult,
    SourceCropReference,
    SpatialTransformTrace,
    Timestamp,
    compute_crop_sharpness_and_hash,
    compute_surface_normals_from_depth,
    default_depth_manifest,
    default_detector_manifest,
    default_embedding_manifest,
    export_perception_inspection_bundle,
    map_box_and_mask_to_source,
    render_perception_inspector,
)
from spaceteknopolivision.vision.contracts import ImageSpec, PixelFormat, TransformRecord


def test_spat_t006_crop_and_preprocess_inverse_mapping():
    """SPAT-T006: Verify exact inverse mapping of boxes and masks from letterboxed net frame to source."""
    # Source image: 720x1280 (16:9), letterboxed to 640x640
    src_h, src_w = 720, 1280
    net_h, net_w = 640, 640
    record = TransformRecord.create_letterbox(source_hw=(src_h, src_w), target_hw=(net_h, net_w))
    trace = SpatialTransformTrace(image_transform_record=record)

    image = np.full((src_h, src_w, 3), 60, dtype=np.uint8)
    # Place a textured object at [x1=320, y1=180, x2=640, y2=540] in source coordinates
    gt_src_box = (320.0, 180.0, 640.0, 540.0)
    yy, xx = np.meshgrid(np.arange(180, 540), np.arange(320, 640), indexing="ij")
    image[180:540, 320:640, 0] = ((xx + yy) % 255).astype(np.uint8)
    image[180:540, 320:640, 1] = ((xx * 2) % 255).astype(np.uint8)

    # Map source box to net coordinates
    nx1, ny1 = record.source_to_net_xy(gt_src_box[0], gt_src_box[1])
    nx2, ny2 = record.source_to_net_xy(gt_src_box[2], gt_src_box[3])
    box_net = (nx1, ny1, nx2, ny2)

    # Create a network-space binary mask covering [ny1:ny2, nx1:nx2]
    mask_net = np.zeros((net_h, net_w), dtype=np.uint8)
    ix1, iy1 = int(round(nx1)), int(round(ny1))
    ix2, iy2 = int(round(nx2)), int(round(ny2))
    mask_net[iy1:iy2, ix1:ix2] = 1

    bbox_src, mask_src, touches_border = map_box_and_mask_to_source(
        bbox_net_xyxy=box_net,
        source_hw=(src_h, src_w),
        transform_trace=trace,
        mask_net_hw=mask_net,
    )
    sharpness, crop_sha, crop_hw = compute_crop_sharpness_and_hash(image, bbox_src)

    # 1. Exact box inverse round-trip (< 1e-4 px)
    assert np.allclose(bbox_src, gt_src_box, atol=1e-4)
    assert not touches_border
    assert crop_hw == (360, 320)
    assert sharpness > 0.05
    assert len(crop_sha) == 64

    # 2. Mask in source frame has source resolution and high IoU with ground-truth source region
    assert mask_src is not None
    assert mask_src.shape == (src_h, src_w)
    gt_mask_src = np.zeros((src_h, src_w), dtype=bool)
    gt_mask_src[180:540, 320:640] = True
    intersection = np.logical_and(mask_src > 0, gt_mask_src).sum()
    union = np.logical_or(mask_src > 0, gt_mask_src).sum()
    iou = float(intersection) / float(max(1, union))
    assert iou > 0.97

    # 3. Border-touch detection when object touches source boundary
    nx_border_1, ny_border_1 = record.source_to_net_xy(0.0, 100.0)
    nx_border_2, ny_border_2 = record.source_to_net_xy(150.0, 300.0)
    _, _, border_touches = map_box_and_mask_to_source(
        bbox_net_xyxy=(nx_border_1, ny_border_1, nx_border_2, ny_border_2),
        source_hw=(src_h, src_w),
        transform_trace=trace,
    )
    assert border_touches is True


def test_spat_t007_single_image_perception_schema_and_statuses():
    """SPAT-T007: Verify OK_WITH_DETECTIONS, NO_DETECTIONS, UNKNOWN_PROPOSALS_ONLY, and metric 3D gating."""
    h, w = 240, 320
    rng = np.random.default_rng(123)
    img = rng.integers(30, 180, size=(h, w, 3), dtype=np.uint8)
    img[50:150, 80:200] = [230, 60, 40]

    fk = FrameKey(session_id="sess-t007", stream_id="cam0", sequence_id=1, capture_timestamp_ns=2_000_000)

    # Case A: Known detection with uncalibrated depth -> ScaleStatus.RELATIVE_UNSCALED (no metric 3D centroid)
    cfg_unscaled = SingleImagePerceptionConfig(
        confidence_threshold=0.15,
        unknown_score_threshold=0.40,
        enable_depth=True,
        enable_surface_normals=True,
        depth_scale_status=ScaleStatus.RELATIVE_UNSCALED,
    )
    pipeline_unscaled = SingleImagePerceptionBaseline(config=cfg_unscaled)
    pkt_unscaled = FramePacket(
        frame_key=fk,
        timestamp=Timestamp(capture_timestamp_ns=2_000_000, monotonic_timestamp_ns=2_000_000),
        image_spec=ImageSpec(width=w, height=h, channels=3, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("cal-unscaled", 1),
        pixel_buffer=img,
        depth_buffer_m=np.full((h, w), 2.5, dtype=np.float32),
        depth_mode=DepthMeasurementMode.RELATIVE_INVERSE_DEPTH,
    )
    det_known = {
        "boxes": [[80.0, 50.0, 200.0, 150.0]],
        "scores": [0.91],
        "labels": [2],
        "class_names": {2: "agv_pallet"},
    }
    res_unscaled = pipeline_unscaled.process_packet(pkt_unscaled, raw_detections_net=det_known)
    assert res_unscaled.outcome_status == PerceptionOutcomeStatus.OK_WITH_DETECTIONS
    assert len(res_unscaled.regions) == 1
    obs0 = res_unscaled.regions[0]
    assert obs0.is_known_class is True
    assert obs0.class_id == 2
    assert obs0.class_label == "agv_pallet"
    assert obs0.scale_status == ScaleStatus.RELATIVE_UNSCALED
    assert obs0.centroid_camera_m is None
    assert obs0.centroid_covariance_3d is None
    assert obs0.appearance_embedding is not None
    assert obs0.appearance_embedding.shape == (128,)
    assert np.isclose(np.linalg.norm(obs0.appearance_embedding), 1.0, atol=1e-4)

    # Case B: Calibrated metric depth -> ScaleStatus.METRIC_CONFIRMED with 3D centroid + PSD covariance + surface normals
    cam_contract = CameraModelContract(
        calibration_id=CalibrationId("cal-phase4-metric", 1),
        camera_frame=CoordinateFrameId.camera("0"),
        distortion_model=DistortionModel.PINHOLE_IDEAL,
        intrinsics=CameraIntrinsics(fx=280.0, fy=280.0, cx=160.0, cy=120.0, width=w, height=h),
    )
    cfg_metric = SingleImagePerceptionConfig(
        confidence_threshold=0.15,
        unknown_score_threshold=0.40,
        enable_depth=True,
        enable_surface_normals=True,
        depth_scale_status=ScaleStatus.METRIC_CONFIRMED,
    )
    pipeline_metric = SingleImagePerceptionBaseline(config=cfg_metric)
    pkt_metric = FramePacket(
        frame_key=fk,
        timestamp=Timestamp(capture_timestamp_ns=2_000_000, monotonic_timestamp_ns=2_000_000),
        image_spec=ImageSpec(width=w, height=h, channels=3, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("cal-phase4-metric", 1),
        pixel_buffer=img,
        depth_buffer_m=np.full((h, w), 2.5, dtype=np.float32),
        depth_mode=DepthMeasurementMode.Z_DEPTH_METERS,
    )
    res_metric = pipeline_metric.process_packet(
        pkt_metric,
        camera=cam_contract,
        raw_detections_net=det_known,
    )
    assert res_metric.outcome_status == PerceptionOutcomeStatus.OK_WITH_DETECTIONS
    obs_m = res_metric.regions[0]
    assert obs_m.scale_status == ScaleStatus.METRIC_CONFIRMED
    assert obs_m.centroid_camera_m is not None
    assert np.isclose(obs_m.centroid_camera_m[2], 2.5, atol=1e-2)
    assert obs_m.centroid_covariance_3d is not None
    assert obs_m.centroid_covariance_3d.validate_psd().ok
    assert res_metric.surface_normals_cam is not None
    assert res_metric.surface_normals_cam.shape == (h, w, 3)

    # Case C: Empty scene -> NO_DETECTIONS (no crashes, explicit status)
    blank_img = np.zeros((h, w, 3), dtype=np.uint8)
    pkt_empty = FramePacket(
        frame_key=fk,
        timestamp=Timestamp(capture_timestamp_ns=2_000_000, monotonic_timestamp_ns=2_000_000),
        image_spec=ImageSpec(width=w, height=h, channels=3, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("cal-phase4-metric", 1),
        pixel_buffer=blank_img,
    )
    res_empty = pipeline_metric.process_packet(
        pkt_empty,
        raw_detections_net={"boxes": [], "scores": [], "labels": []},
    )
    assert res_empty.outcome_status == PerceptionOutcomeStatus.NO_DETECTIONS
    assert len(res_empty.regions) == 0

    # Case D: Only sub-threshold proposals -> UNKNOWN_PROPOSALS_ONLY with class_id=-1, is_known_class=False
    det_subthreshold = {
        "boxes": [[40.0, 40.0, 120.0, 110.0]],
        "scores": [0.22],  # Between confidence_threshold (0.15) and unknown_score_threshold (0.40)
        "labels": [5],
        "class_names": {5: "mystery_box"},
    }
    res_unknown = pipeline_metric.process_packet(pkt_metric, raw_detections_net=det_subthreshold)
    assert res_unknown.outcome_status == PerceptionOutcomeStatus.UNKNOWN_PROPOSALS_ONLY
    assert len(res_unknown.regions) == 1
    u_obs = res_unknown.regions[0]
    assert u_obs.is_known_class is False
    assert u_obs.class_id == -1
    assert u_obs.class_label == "unknown_object"


def test_model_manifest_and_provenance_validation():
    """Verify PerceptionModelManifest license, redistribution, and preprocess provenance."""
    det_m = default_detector_manifest()
    emb_m = default_embedding_manifest()
    dep_m = default_depth_manifest()

    for m in (det_m, emb_m, dep_m):
        assert m.validate().ok
        d = m.to_dict()
        assert d["manifest_id"]["model_name"]
        assert d["manifest_id"]["weights_sha256"]
        assert d["license_spdx"]
        assert d["redistribution_allowed"] is True
        restored = PerceptionModelManifest.from_dict(d)
        assert restored == m

    # Non-commercial AGPL without redistribution flag must be constructible and accurately flagged
    restricted = PerceptionModelManifest(
        manifest_id=ModelManifestId("ext_agpl_model", "1.0.0", "ab" * 32),
        task_kind="detection",
        license_spdx="AGPL-3.0-only",
        redistribution_allowed=False,
        capabilities=int(PerceptionCapabilityFlags.DETECTION_2D),
        preprocess=PreprocessManifest(target_hw=(640, 640)),
    )
    assert restricted.validate().ok
    assert restricted.redistribution_allowed is False


def test_inspector_and_cli_sdk_parity(tmp_path: Path):
    """Verify visual inspector rendering and CLI vs Python SDK parity."""
    rng = np.random.default_rng(42)
    img = rng.integers(40, 200, size=(240, 320, 3), dtype=np.uint8)
    img[60:140, 80:180] = [220, 50, 50]
    raw_dets = {
        "boxes": [[80.0, 60.0, 180.0, 140.0]],
        "scores": [0.92],
        "labels": [0],
        "class_names": {0: "synthetic_object"},
    }
    fk = FrameKey(session_id="cli-inspect", stream_id="cam0", sequence_id=0, capture_timestamp_ns=1_000_000)
    pkt = FramePacket(
        frame_key=fk,
        timestamp=Timestamp(capture_timestamp_ns=1_000_000, monotonic_timestamp_ns=1_000_000),
        image_spec=ImageSpec(width=320, height=240, channels=3, format=PixelFormat.RGB8),
        calibration_id=CalibrationId("default-cal", 1),
        pixel_buffer=img,
    )
    cfg = SingleImagePerceptionConfig(
        confidence_threshold=0.10,
        unknown_score_threshold=0.35,
    )
    pipeline = SingleImagePerceptionBaseline(config=cfg)
    sdk_res = pipeline.process_packet(pkt, raw_detections_net=raw_dets)

    bundle_dir = tmp_path / "sdk_bundle"
    report = export_perception_inspection_bundle(sdk_res, bundle_dir, save_crops=True)
    assert (bundle_dir / "inspection_report.json").is_file()
    assert (bundle_dir / "inspector_overlay.ppm").is_file()
    assert len(report["artifacts"]["crop_paths"]) == 1

    # Run CLI `stv session inspect-image --source synthetic` with the same seed and thresholds
    cli_json = tmp_path / "cli_perception.json"
    cli_overlay = tmp_path / "cli_overlay.ppm"
    cmd = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "inspect-image",
        "--source",
        "synthetic",
        "--seed",
        "42",
        "--conf-threshold",
        "0.35",
        "--unknown-threshold",
        "0.10",
        "--output-json",
        str(cli_json),
        "--output-overlay",
        str(cli_overlay),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "OK_WITH_DETECTIONS" in proc.stdout
    assert cli_json.is_file()
    assert cli_overlay.is_file()

    sdk_payload = sdk_res.to_dict()
    cli_payload = json.loads(cli_json.read_text(encoding="utf-8"))

    assert sdk_payload["outcome_status"] == cli_payload["outcome_status"] == "OK_WITH_DETECTIONS"
    assert sdk_payload["region_count"] == cli_payload["region_count"] == 1
    assert sdk_payload["regions"][0]["bbox_source_xyxy"] == cli_payload["regions"][0]["bbox_source_xyxy"]
    assert sdk_payload["regions"][0]["crop_ref"]["crop_sha256"] == cli_payload["regions"][0]["crop_ref"]["crop_sha256"]
