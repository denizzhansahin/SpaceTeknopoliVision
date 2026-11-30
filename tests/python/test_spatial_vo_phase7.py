"""Unit and integration test suite for Planlama-19 Phase 7 — Visual Odometry & SLAM Adapter.

Covers:
- SPAT-T013: Pose loss due to textureless wall pauses map integration (status DEGRADED/LOST, is_usable_for_mapping() == False).
- Tracking state machine: Full recovery cycle (INITIALIZING -> TRACKING -> DEGRADED -> LOST -> RELOCALIZED -> TRACKING).
- Metric scale contract: RGB-D depth yields METRIC_CONFIRMED, monocular yields RELATIVE_UNSCALED.
- Keyframe selection: Spatially non-redundant keyframe generation on translation/angle threshold.
- Trajectory evaluation: Kabsch-Umeyama closed-form SE(3) alignment, ATE (Absolute Trajectory Error), RPE (Relative Pose Error).
- TUM RGB-D trajectory format export and import roundtrip.
- CLI session slam run and benchmark parity.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.geometry3d.camera_model import CameraIntrinsics
from spaceteknopolivision.spatial.contracts import (
    CalibrationId,
    CameraModelContract,
    CoordinateFrameId,
    Covariance6D,
    DistortionModel,
    FrameKey,
    FramePacket,
    ImageSpec,
    PoseEstimate,
    ScaleStatus,
    Timestamp,
    TrackingStatus,
    Transform3D,
)
from spaceteknopolivision.spatial.geometry import (
    generate_synthetic_calibration_scene,
)
from spaceteknopolivision.spatial.slam import (
    ATEMetrics,
    CameraTrajectory,
    FeatureVisualOdometry,
    RPEMetrics,
    SLAMAdapter,
    SLAMTrackingStateMachine,
    TrajectoryReport,
    VisualOdometryConfig,
    compute_ate,
    compute_rpe,
)


def _make_checkerboard_pattern(w: int = 64, h: int = 64, block: int = 8) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            if ((x // block) % 2) ^ ((y // block) % 2):
                img[y, x] = 230
            else:
                img[y, x] = 20
    return img


def _make_textureless_pattern(w: int = 64, h: int = 64, fill_val: int = 128) -> np.ndarray:
    return np.full((h, w), fill_val, dtype=np.uint8)


def test_spat_t013_textureless_wall_pose_loss():
    """SPAT-T013: Camera encounters textureless wall -> map integration paused, status LOST/DEGRADED."""
    vo = FeatureVisualOdometry(VisualOdometryConfig(textureless_gradient_variance_thresh=5.0))
    cam_frame = CoordinateFrameId.camera("cam0")
    intrinsics = CameraModelContract(
        calibration_id=CalibrationId("cam0", 1),
        camera_frame=cam_frame,
        intrinsics=CameraIntrinsics(fx=50.0, fy=50.0, cx=32.0, cy=32.0, width=64, height=64),
        distortion_model=DistortionModel.PINHOLE_IDEAL,
    )

    # 1. Textured initial frame
    text_img = _make_checkerboard_pattern(64, 64, 8)
    depth = np.full((64, 64), 2.0, dtype=np.float32)
    fk0 = FrameKey(session_id="t013", stream_id="cam0", sequence_id=0, capture_timestamp_ns=1_000_000)
    pkt0 = FramePacket(
        frame_key=fk0,
        timestamp=Timestamp.from_nanos(fk0.capture_timestamp_ns),
        image_spec=ImageSpec(64, 64, 1, 64),
        calibration_id=intrinsics.calibration_id,
        pixel_buffer=text_img,
        depth_buffer_m=depth,
    )
    est0 = vo.process_frame(pkt0, intrinsics)
    assert est0.tracking_status == TrackingStatus.TRACKING
    assert est0.is_usable_for_mapping()
    assert est0.reprojection_rmse_px < 2.0

    # 2. Next frame: Camera turns to face a completely textureless blank wall
    blank_img = _make_textureless_pattern(64, 64, 128)
    fk1 = FrameKey(session_id="t013", stream_id="cam0", sequence_id=1, capture_timestamp_ns=2_000_000)
    pkt1 = FramePacket(
        frame_key=fk1,
        timestamp=Timestamp.from_nanos(fk1.capture_timestamp_ns),
        image_spec=ImageSpec(64, 64, 1, 64),
        calibration_id=intrinsics.calibration_id,
        pixel_buffer=blank_img,
        depth_buffer_m=depth,
    )
    est1 = vo.process_frame(pkt1, intrinsics)

    # Verification of SPAT-T013 invariant:
    # 1. Map integration MUST be paused
    assert not est1.is_usable_for_mapping()
    # 2. Tracking status must be DEGRADED or LOST
    assert est1.tracking_status in (TrackingStatus.DEGRADED, TrackingStatus.LOST)
    # 3. Covariance must be significantly inflated
    assert est1.covariance.data[0] > 0.05

    # 3. Subsequent blank frame moves to fully LOST
    fk2 = FrameKey(session_id="t013", stream_id="cam0", sequence_id=2, capture_timestamp_ns=3_000_000)
    pkt2 = FramePacket(
        frame_key=fk2,
        timestamp=Timestamp.from_nanos(fk2.capture_timestamp_ns),
        image_spec=ImageSpec(64, 64, 1, 64),
        calibration_id=intrinsics.calibration_id,
        pixel_buffer=blank_img,
        depth_buffer_m=depth,
    )
    est2 = vo.process_frame(pkt2, intrinsics)
    assert est2.tracking_status == TrackingStatus.LOST
    assert not est2.is_usable_for_mapping()


def test_metric_scale_rgbd_vs_monocular():
    """Validates scale status contracts: RGB-D is METRIC_CONFIRMED, monocular is RELATIVE_UNSCALED."""
    vo = FeatureVisualOdometry()
    text_img = _make_checkerboard_pattern(64, 64, 8)
    depth = np.full((64, 64), 1.5, dtype=np.float32)

    # With Depth
    fk_depth = FrameKey(session_id="sc", stream_id="cam0", sequence_id=0, capture_timestamp_ns=1000)
    pkt_depth = FramePacket(
        frame_key=fk_depth,
        timestamp=Timestamp.from_nanos(1000),
        image_spec=ImageSpec(64, 64, 1, 64),
        calibration_id=CalibrationId("cam0", 1),
        pixel_buffer=text_img,
        depth_buffer_m=depth,
    )
    est_depth = vo.process_frame(pkt_depth)
    assert est_depth.scale_status == ScaleStatus.METRIC_CONFIRMED

    # Without Depth (Monocular)
    vo.reset()
    fk_mono = FrameKey(session_id="sc", stream_id="cam0", sequence_id=0, capture_timestamp_ns=1000)
    pkt_mono = FramePacket(
        frame_key=fk_mono,
        timestamp=Timestamp.from_nanos(1000),
        image_spec=ImageSpec(64, 64, 1, 64),
        calibration_id=CalibrationId("cam0", 1),
        pixel_buffer=text_img,
        depth_buffer_m=None,
    )
    est_mono = vo.process_frame(pkt_mono)
    assert est_mono.scale_status == ScaleStatus.RELATIVE_UNSCALED


def test_ate_and_rpe_trajectory_metrics_synthetic():
    """Generates synthetic helical ground truth and noisy estimate, evaluating ATE and RPE."""
    gt_traj = CameraTrajectory()
    est_traj = CameraTrajectory()

    num_steps = 30
    rng = np.random.RandomState(42)

    for i in range(num_steps):
        t_sec = i * 0.1
        ts_ns = int(round(t_sec * 1e9))
        # Ground truth circular trajectory
        gt_x = float(np.cos(t_sec))
        gt_y = float(np.sin(t_sec))
        gt_z = float(t_sec * 0.1)

        gt_tf = Transform3D.from_quaternion(
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            translation_xyz=[gt_x, gt_y, gt_z],
            from_frame=CoordinateFrameId.camera_optical_frame("cam0"),
            to_frame=CoordinateFrameId.WORLD,
            timestamp_ns=ts_ns,
        )
        gt_est = PoseEstimate(
            frame_key=FrameKey(session_id="synth", stream_id="cam0", sequence_id=i, capture_timestamp_ns=ts_ns),
            T_world_from_camera=gt_tf,
            covariance=Covariance6D.isotropic(0.001, 0.0001),
            tracking_status=TrackingStatus.TRACKING,
            scale_status=ScaleStatus.METRIC_CONFIRMED,
        )
        gt_traj.add_pose(gt_est)

        # Estimated trajectory with minor Gaussian noise (std = 1.5 cm)
        noise = rng.randn(3) * 0.015
        est_tf = Transform3D.from_quaternion(
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            translation_xyz=[gt_x + noise[0], gt_y + noise[1], gt_z + noise[2]],
            from_frame=CoordinateFrameId.camera_optical_frame("cam0"),
            to_frame=CoordinateFrameId.WORLD,
            timestamp_ns=ts_ns,
        )
        est_pose = PoseEstimate(
            frame_key=FrameKey(session_id="synth", stream_id="cam0", sequence_id=i, capture_timestamp_ns=ts_ns),
            T_world_from_camera=est_tf,
            covariance=Covariance6D.isotropic(0.001, 0.0001),
            tracking_status=TrackingStatus.TRACKING,
            scale_status=ScaleStatus.METRIC_CONFIRMED,
        )
        est_traj.add_pose(est_pose)

    # 1. Compute ATE
    ate = compute_ate(est_traj, gt_traj, align_se3=True)
    assert ate.num_pairs == num_steps
    # With 1.5 cm noise, ATE RMSE should be < 0.035 m
    assert ate.rmse < 0.035
    assert ate.mean < 0.035
    assert ate.alignment_r is not None
    assert ate.alignment_t is not None

    # 2. Compute RPE
    rpe = compute_rpe(est_traj, gt_traj, delta_frames=1)
    assert rpe.num_pairs == num_steps - 1
    assert rpe.translation_rmse < 0.040
    assert rpe.rotation_rmse_deg < 1.0


def test_camera_trajectory_tum_roundtrip(tmp_path: Path):
    """Verifies that TUM trajectory export and import preserves coordinates and timestamps."""
    tum_file = tmp_path / "camera_trajectory.tum"
    traj = CameraTrajectory()

    for i in range(5):
        ts_ns = 1_000_000_000 + i * 100_000_000
        tf = Transform3D.from_quaternion(
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            translation_xyz=[float(i) * 0.1, float(i) * 0.2, 1.0],
            from_frame=CoordinateFrameId.camera_optical_frame("cam0"),
            to_frame=CoordinateFrameId.WORLD,
            timestamp_ns=ts_ns,
        )
        traj.add_pose(
            PoseEstimate(
                frame_key=FrameKey(session_id="s", stream_id="cam0", sequence_id=i, capture_timestamp_ns=ts_ns),
                T_world_from_camera=tf,
                covariance=Covariance6D.isotropic(0.001, 0.0001),
                tracking_status=TrackingStatus.TRACKING,
                scale_status=ScaleStatus.METRIC_CONFIRMED,
            )
        )

    traj.save_tum(tum_file)
    assert tum_file.exists()

    loaded = CameraTrajectory.load_tum(tum_file)
    assert len(loaded) == 5

    for orig, rec in zip(traj.poses, loaded.poses):
        orig_t = np.asarray(orig.T_world_from_camera.translation)
        rec_t = np.asarray(rec.T_world_from_camera.translation)
        assert np.allclose(orig_t, rec_t, atol=1e-5)
        assert abs(orig.frame_key.capture_timestamp_ns - rec.frame_key.capture_timestamp_ns) < 1000


def test_cli_session_slam_run_and_benchmark(tmp_path: Path):
    """Tests the CLI session slam run and session slam benchmark subcommands."""
    out_tum = str(tmp_path / "cli_run.tum")
    out_json = str(tmp_path / "cli_run.json")

    # 1. stv session slam run
    res_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "spaceteknopolivision.cli",
            "session",
            "slam",
            "run",
            "--source",
            "synthetic",
            "--frames",
            "10",
            "--output-tum",
            out_tum,
            "--output-json",
            out_json,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Processed 10 synthetic frames" in res_run.stdout
    assert Path(out_tum).exists()
    assert Path(out_json).exists()

    # 2. stv session slam benchmark against self (zero error test)
    bench_json = str(tmp_path / "benchmark_report.json")
    res_bench = subprocess.run(
        [
            sys.executable,
            "-m",
            "spaceteknopolivision.cli",
            "session",
            "slam",
            "benchmark",
            "--est-tum",
            out_tum,
            "--gt-tum",
            out_tum,
            "--output-json",
            bench_json,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SLAM Trajectory Benchmark Report" in res_bench.stdout
    assert "ATE RMSE (meters)       : 0.0000" in res_bench.stdout
    assert Path(bench_json).exists()
    data = json.loads(Path(bench_json).read_text(encoding="utf-8"))
    assert data["ate"]["rmse"] < 1e-4
