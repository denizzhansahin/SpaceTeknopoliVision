"""Unit and integration tests for Phase 13: Multi-View 3D Object Memory (Planlama-19 Faz 13)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spaceteknopolivision.spatial.contracts import (
    CalibrationId,
    CameraIntrinsics,
    CameraModelContract,
    CoordinateFrameId,
    DistortionModel,
    EntityId,
    EntityRecord,
    IdentityStatus,
    Transform3D,
)
from spaceteknopolivision.spatial.entities.object_3d import (
    BoundingBox3D,
    Object3DFusionPipeline,
    ObjectGeometry3D,
    SurfelPoint,
    ViewpointCoverageTracker,
)
from spaceteknopolivision.spatial.entities.store import EntityStore


@pytest.fixture
def pinhole_camera() -> CameraModelContract:
    return CameraModelContract(
        calibration_id=CalibrationId("cam0", 1),
        camera_frame=CoordinateFrameId.camera("cam0"),
        intrinsics=CameraIntrinsics(width=64, height=64, fx=50.0, fy=50.0, cx=32.0, cy=32.0),
        distortion_model=DistortionModel.PINHOLE_IDEAL,
    )


def test_deprojection_and_object_centric_transformation(pinhole_camera: CameraModelContract):
    # Depth map 64x64 with planar target at z = 2.0m
    depth = np.zeros((64, 64), dtype=np.float32)
    mask = np.zeros((64, 64), dtype=np.uint8)

    # 10x10 patch centered at (32, 32)
    depth[27:37, 27:37] = 2.0
    mask[27:37, 27:37] = 255

    # Object is centered at camera translation (0, 0, 2.0)
    T_C_O = Transform3D.from_quaternion(
        quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        translation_xyz=(0.0, 0.0, 2.0),
        from_frame=CoordinateFrameId.object_frame("cup_01"),
        to_frame=CoordinateFrameId.camera("cam0"),
    )

    pts_obj, _ = Object3DFusionPipeline.deproject_masked_depth(
        depth_map=depth,
        mask=mask,
        camera=pinhole_camera,
        T_C_O=T_C_O,
    )

    assert len(pts_obj) == 100
    # Mean of object coordinates should be at origin
    mean_xyz = np.mean(pts_obj, axis=0)
    assert np.allclose(mean_xyz, [0.0, 0.0, 0.0], atol=0.05)


def test_multi_view_voxel_fusion_and_coverage(pinhole_camera: CameraModelContract):
    geom = ObjectGeometry3D("test_box", voxel_size_m=0.01)
    pipeline = Object3DFusionPipeline(voxel_size_m=0.01)

    # Observe object from 4 distinct azimuth angles: 0, 90, 180, 270 degrees
    # Target object is a 10x10 cm surface
    for angle_deg in [0.0, 90.0, 180.0, 270.0]:
        rad = math.radians(angle_deg)
        dist = 2.0
        T_C_O = Transform3D.from_rotation_vector(
            rvec_rad=(0.0, rad, 0.0),
            translation_xyz=(0.0, 0.0, dist),
            from_frame=CoordinateFrameId.object_frame("test_box"),
            to_frame=CoordinateFrameId.camera("cam0"),
        )

        depth = np.full((64, 64), dist, dtype=np.float32)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[28:36, 28:36] = 255

        pipeline.process_observation(
            geometry=geom,
            depth_map=depth,
            mask=mask,
            camera=pinhole_camera,
            T_C_O=T_C_O,
            pose_uncertainty_m=0.01,
            timestamp_ns=int(angle_deg * 1000),
        )

    # 4 distinct quadrants covered -> coverage >= 4/16 = 0.25
    assert geom.coverage_tracker.coverage_score >= 0.25
    assert geom.num_points > 0
    assert geom.geometry_quality_score > 0.30


def test_moving_object_invariance_prevents_world_stale_fusion(pinhole_camera: CameraModelContract):
    """Moving objects must maintain consistent local geometry without smearing across stale world poses."""
    geom = ObjectGeometry3D("moving_phone", voxel_size_m=0.01)
    pipeline = Object3DFusionPipeline(voxel_size_m=0.01)

    # Epoch 1: Phone is at (0, 0, 1.5)
    depth1 = np.full((64, 64), 1.5, dtype=np.float32)
    mask1 = np.zeros((64, 64), dtype=np.uint8)
    mask1[30:34, 30:34] = 255
    T1 = Transform3D.from_quaternion(
        quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        translation_xyz=(0.0, 0.0, 1.5),
        from_frame=CoordinateFrameId.object_frame("moving_phone"),
        to_frame=CoordinateFrameId.camera("cam0"),
    )
    pipeline.process_observation(geom, depth1, mask1, pinhole_camera, T1)
    c1 = geom.compute_centroid()

    # Epoch 2: Phone is picked up and moved to (0.5, 0.2, 2.0)
    depth2 = np.full((64, 64), 2.0, dtype=np.float32)
    mask2 = np.zeros((64, 64), dtype=np.uint8)
    # Project (0.5, 0.2) to pixels: u = 32 + 50*0.5/2.0 = 44.5, v = 32 + 50*0.2/2.0 = 37.0
    mask2[35:39, 42:46] = 255
    T2 = Transform3D.from_quaternion(
        quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        translation_xyz=(0.5, 0.2, 2.0),
        from_frame=CoordinateFrameId.object_frame("moving_phone"),
        to_frame=CoordinateFrameId.camera("cam0"),
    )
    pipeline.process_observation(geom, depth2, mask2, pinhole_camera, T2)
    c2 = geom.compute_centroid()

    # Centroid in local frame must remain identical (within voxel tolerance)
    assert math.isclose(c1[0], c2[0], abs_tol=0.02)
    assert math.isclose(c1[1], c2[1], abs_tol=0.02)
    assert math.isclose(c1[2], c2[2], abs_tol=0.02)


def test_identity_and_geometry_quality_decoupling(pinhole_camera: CameraModelContract):
    """Identity status (PROVISIONAL vs CONFIRMED) is decoupled from physical 3D geometry quality."""
    store = EntityStore(":memory:")

    # 1. Provisional novel object with HIGH geometry quality
    novel_rec = EntityRecord(
        entity_id=EntityId("provisional_mug"),
        canonical_label="new_object_1",
        identity_status=IdentityStatus.PROVISIONAL,
    )
    store.register_entity(novel_rec)

    geom_novel = ObjectGeometry3D("provisional_mug", voxel_size_m=0.01)
    # Simulate high coverage and dense points
    for az in range(8):
        pts = np.random.uniform(-0.05, 0.05, size=(40, 3)).astype(np.float32)
        geom_novel.fuse_points(pts, base_weight=1.0, viewing_azimuth_rad=az * (2 * math.pi / 8.0))

    store.save_3d_geometry("provisional_mug", geom_novel)
    assert novel_rec.identity_status == IdentityStatus.PROVISIONAL
    assert geom_novel.geometry_quality_score >= 0.70  # High geometry quality despite provisional identity!

    # 2. Confirmed object with LOW geometry quality (single distant observation)
    conf_rec = EntityRecord(
        entity_id=EntityId("known_laptop"),
        canonical_label="laptop",
        identity_status=IdentityStatus.CONFIRMED,
    )
    store.register_entity(conf_rec)

    geom_conf = ObjectGeometry3D("known_laptop", voxel_size_m=0.01)
    pts_single = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    geom_conf.fuse_points(pts_single, base_weight=0.1, viewing_azimuth_rad=0.0)
    store.save_3d_geometry("known_laptop", geom_conf)

    assert conf_rec.identity_status == IdentityStatus.CONFIRMED
    assert geom_conf.geometry_quality_score < 0.30  # Low geometry quality despite confirmed identity!


def test_sqlite_persistence_and_binary_blobs(tmp_path: Path):
    db_file = tmp_path / "test_geom.db"
    store = EntityStore(str(db_file))

    rec = EntityRecord(entity_id=EntityId("statue_01"), canonical_label="statue")
    store.register_entity(rec)

    geom = ObjectGeometry3D("statue_01", voxel_size_m=0.005)
    pts = np.array([
        [0.01, 0.02, 0.03],
        [-0.01, 0.05, 0.10],
        [0.00, -0.02, 0.08],
    ], dtype=np.float32)
    cols = np.array([
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
    ], dtype=np.uint8)

    geom.fuse_points(pts, colors=cols, base_weight=2.5, viewing_azimuth_rad=1.2, viewing_elevation_rad=0.3, timestamp_ns=9999)
    store.save_3d_geometry("statue_01", geom)
    store.close()

    # Reopen from disk
    store2 = EntityStore(str(db_file))
    loaded = store2.get_3d_geometry("statue_01")
    assert loaded is not None
    assert loaded.num_points == 3
    assert loaded.voxel_size_m == 0.005
    assert loaded.last_updated_ns == 9999
    assert loaded.coverage_tracker.total_observations == 1

    # Check exact coordinate parity
    loaded_pts = np.array([s.position for s in loaded.surfels], dtype=np.float32)
    assert np.allclose(loaded_pts, pts, atol=1e-4)

    # Check colors
    loaded_cols = np.array([s.color for s in loaded.surfels], dtype=np.uint8)
    assert np.array_equal(loaded_cols, cols)
    store2.close()


def test_ply_export_ascii_and_binary(tmp_path: Path):
    geom = ObjectGeometry3D("car_model")
    pts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    cols = np.array([
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
    ], dtype=np.uint8)
    geom.fuse_points(pts, colors=cols)

    # 1. ASCII PLY
    ply_ascii = tmp_path / "model_ascii.ply"
    assert geom.export_ply(ply_ascii, binary=False) is True
    assert ply_ascii.exists()
    content_ascii = ply_ascii.read_text(encoding="utf-8")
    assert "ply" in content_ascii
    assert "format ascii 1.0" in content_ascii
    assert "element vertex 3" in content_ascii
    assert "end_header" in content_ascii

    # 2. Binary PLY
    ply_bin = tmp_path / "model_bin.ply"
    assert geom.export_ply(ply_bin, binary=True) is True
    assert ply_bin.exists()
    assert ply_bin.stat().st_size > len("format binary_little_endian 1.0")


def test_cli_entity_reconstruct_inspect_and_export(tmp_path: Path):
    import spaceteknopolivision.cv as stv_cv

    db_path = tmp_path / "test_cli_3d.db"
    depth_path = tmp_path / "depth.png"
    mask_path = tmp_path / "mask.png"
    out_ply = tmp_path / "reconstructed.ply"
    out_json = tmp_path / "summary.json"

    # Synthetic depth (in cm so /100 gives meters)
    depth_img = np.full((48, 48), 150, dtype=np.uint8)
    mask_img = np.zeros((48, 48), dtype=np.uint8)
    mask_img[18:30, 18:30] = 255

    stv_cv.imwrite(str(depth_path), depth_img)
    stv_cv.imwrite(str(mask_path), mask_img)

    # 1. CLI reconstruct-3d
    cmd_rec = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "entity",
        "reconstruct-3d",
        "--db",
        str(db_path),
        "--entity-id",
        "robot_gripper",
        "--depth",
        str(depth_path),
        "--mask",
        str(mask_path),
        "--tz",
        "1.5",
        "--output-ply",
        str(out_ply),
        "--output-json",
        str(out_json),
    ]
    res_rec = subprocess.run(cmd_rec, capture_output=True, text=True, check=True)
    assert "Multi-View 3D Object Reconstruction" in res_rec.stdout
    assert "Total Surfel Points" in res_rec.stdout
    assert out_ply.exists()
    assert out_json.exists()

    rec_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert rec_data["entity_id"] == "robot_gripper"
    assert rec_data["num_points"] > 0

    # 2. CLI inspect-3d
    out_insp_json = tmp_path / "insp.json"
    cmd_insp = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "entity",
        "inspect-3d",
        "--db",
        str(db_path),
        "--entity-id",
        "robot_gripper",
        "--output-json",
        str(out_insp_json),
    ]
    res_insp = subprocess.run(cmd_insp, capture_output=True, text=True, check=True)
    assert "3D Object Geometry Inspector: robot_gripper" in res_insp.stdout
    assert out_insp_json.exists()

    # 3. CLI export-ply
    exported_ply = tmp_path / "exported.ply"
    cmd_export = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "entity",
        "export-ply",
        "--db",
        str(db_path),
        "--entity-id",
        "robot_gripper",
        "--output-ply",
        str(exported_ply),
    ]
    res_export = subprocess.run(cmd_export, capture_output=True, text=True, check=True)
    assert "Successfully exported 3D model" in res_export.stdout
    assert exported_ply.exists()
