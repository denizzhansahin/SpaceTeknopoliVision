"""SpaceTeknopoliVision — Phase 3 Calibration & 3D Geometry Tests (Planlama-19).

Verifies:
- SPAT-T003: Pinhole, Brown-Conrady, and Kannala-Brandt fisheye project/unproject round-trip & QA.
- SPAT-T004: Metric depth deprojection, invalid/NaN/Inf/zero/range/relative depth rejection, and covariance.
- SPAT-T005: Preprocess resize/crop/letterbox intrinsics adaptation invariance (`TransformRecord` + `CameraModelContract`).
- SPAT-T023: Analytical C++/Python mathematical parity for deprojection and world-frame covariance propagation.
- CalibrationLoader JSON/YAML round-trip & 3D coordinate axis + depth QA visualization renderer.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from spaceteknopolivision.geometry3d.camera_model import CameraIntrinsics
from spaceteknopolivision.spatial import (
    CalibrationBundle,
    CalibrationId,
    CalibrationLoader,
    CameraModelContract,
    CoordinateFrameId,
    Covariance3D,
    Covariance6D,
    DepthMeasurementMode,
    DepthRejectReason,
    DistortionModel,
    ScaleStatus,
    SpatialTransformTrace,
    Transform3D,
    deproject_depth_map,
    deproject_pixel_with_covariance,
    evaluate_reprojection_qa,
    generate_synthetic_calibration_scene,
    render_spatial_axes_and_depth_qa,
    stereo_disparity_to_depth_with_variance,
    transform_point_and_covariance_to_world,
)
from spaceteknopolivision.vision.contracts import ImageSpec, TransformRecord


def test_spat_t003_project_unproject_roundtrip_all_models() -> None:
    """SPAT-T003: Pinhole, Brown-Conrady, and Kannala-Brandt fisheye round-trip accuracy."""
    for model in (
        DistortionModel.PINHOLE_IDEAL,
        DistortionModel.BROWN_CONRADY,
        DistortionModel.FISHEYE_KANNALA_BRANDT,
    ):
        scene = generate_synthetic_calibration_scene(
            width=640,
            height=480,
            fx=525.0,
            fy=520.0,
            distortion_model=model,
            with_distortion=(model != DistortionModel.PINHOLE_IDEAL),
            seed=101,
        )
        cam = scene.bundle.get_camera(scene.camera_id)
        assert cam is not None
        report = evaluate_reprojection_qa(
            camera=cam,
            points_camera_xyz=scene.landmarks_camera_m,
            max_rmse_px=1e-4,
            max_ray_angle_rad=1e-5,
        )
        assert report.passed, f"QA failed for {model}: {report.status.message}"
        assert report.reprojection_rmse_px < 1e-5
        assert report.max_ray_roundtrip_error_rad < 1e-6


def test_spat_t005_preprocess_resize_crop_letterbox_intrinsics_invariance() -> None:
    """SPAT-T005: Crop/resize/letterbox adaptation preserves 3D ray and metric deprojection."""
    scene = generate_synthetic_calibration_scene(
        width=640,
        height=480,
        fx=600.0,
        fy=600.0,
        distortion_model=DistortionModel.BROWN_CONRADY,
        with_distortion=True,
    )
    cam_src = scene.bundle.get_camera("cam_left")
    assert cam_src is not None

    # TransformRecord representing letterbox scale 0.5 + pad (10, 20) into 320x240 net
    tr = TransformRecord(
        source_hw=(480, 640),
        target_hw=(240, 320),
        scale_xy=(0.5, 0.5),
        pad_ltrb=(10, 20, 10, 20),
    )
    cam_net = scene.bundle.adapt_camera_for_transform_record("cam_left", tr)
    assert cam_net.calibration_id.revision == cam_src.calibration_id.revision + 1

    trace = SpatialTransformTrace(image_transform_record=tr)
    for i in range(10):
        p_cam = scene.landmarks_camera_m[i]
        uv_src, ok_src = cam_src.intrinsics.project(p_cam, apply_distortion=True)
        assert ok_src
        u_net, v_net = trace.source_to_net_pixel(float(uv_src[0]), float(uv_src[1]))
        uv_net_direct, ok_net = cam_net.intrinsics.project(p_cam, apply_distortion=True)
        assert ok_net

        np.testing.assert_allclose(uv_net_direct, [u_net, v_net], atol=1e-10)

        # Unproject from net pixel with adapted camera must match original 3D point
        p_rec_net = cam_net.intrinsics.unproject(
            np.array([u_net, v_net], dtype=np.float64),
            depth=float(p_cam[2]),
            remove_distortion=True,
        )
        np.testing.assert_allclose(p_rec_net, p_cam, atol=1e-7)


def test_spat_t004_depth_validation_and_rejection_reasons() -> None:
    """SPAT-T004: NaN, Inf, zero, negative, out-of-range, and relative depth rejection."""
    scene = generate_synthetic_calibration_scene(with_distortion=False)
    cam = scene.bundle.get_camera("cam_left")
    assert cam is not None

    # 1. NaN depth
    r_nan = deproject_pixel_with_covariance(320.0, 240.0, float("nan"), cam)
    assert not r_nan.valid
    assert r_nan.reject_reason == DepthRejectReason.NON_FINITE_DEPTH

    # 2. Inf depth
    r_inf = deproject_pixel_with_covariance(320.0, 240.0, float("inf"), cam)
    assert not r_inf.valid
    assert r_inf.reject_reason == DepthRejectReason.NON_FINITE_DEPTH

    # 3. Zero & negative depth
    r_zero = deproject_pixel_with_covariance(320.0, 240.0, 0.0, cam)
    assert not r_zero.valid
    assert r_zero.reject_reason == DepthRejectReason.NON_POSITIVE_DEPTH

    r_neg = deproject_pixel_with_covariance(320.0, 240.0, -2.0, cam)
    assert not r_neg.valid
    assert r_neg.reject_reason == DepthRejectReason.NON_POSITIVE_DEPTH

    # 4. Below min range & above max range
    r_min = deproject_pixel_with_covariance(320.0, 240.0, 0.01, cam, min_depth_m=0.05)
    assert not r_min.valid
    assert r_min.reject_reason == DepthRejectReason.BELOW_MIN_RANGE

    r_max = deproject_pixel_with_covariance(320.0, 240.0, 150.0, cam, max_depth_m=80.0)
    assert not r_max.valid
    assert r_max.reject_reason == DepthRejectReason.ABOVE_MAX_RANGE

    # 5. Relative unscaled monocular depth must never be accepted as metric 3D
    r_rel = deproject_pixel_with_covariance(
        320.0,
        240.0,
        2.5,
        cam,
        mode=DepthMeasurementMode.RELATIVE_INVERSE_DEPTH,
        scale_status=ScaleStatus.RELATIVE_UNSCALED,
    )
    assert not r_rel.valid
    assert r_rel.reject_reason == DepthRejectReason.UNSCALED_RELATIVE_DEPTH

    # 6. Out of image bounds pixel
    r_oob = deproject_pixel_with_covariance(700.0, 240.0, 2.5, cam)
    assert not r_oob.valid
    assert r_oob.reject_reason == DepthRejectReason.OUT_OF_IMAGE_BOUNDS

    # 7. Batch depth map deprojection with mixed valid/invalid pixels
    depth_map = np.full((64, 64), 2.5, dtype=np.float64)
    depth_map[0, 0] = float("nan")
    depth_map[0, 1] = 0.0
    depth_map[0, 2] = 0.01
    depth_map[0, 3] = 200.0
    cam_small = cam.scale_and_crop(64, 64, 0.1, 64.0 / 480.0)
    batch = deproject_depth_map(depth_map, cam_small, min_depth_m=0.05, max_depth_m=80.0, stride=1)
    assert batch.points_xyz_m.shape == (64 * 64 - 4, 3)
    assert batch.reject_reason_counts[DepthRejectReason.NON_FINITE_DEPTH.value] == 1
    assert batch.reject_reason_counts[DepthRejectReason.NON_POSITIVE_DEPTH.value] == 1
    assert batch.reject_reason_counts[DepthRejectReason.BELOW_MIN_RANGE.value] == 1
    assert batch.reject_reason_counts[DepthRejectReason.ABOVE_MAX_RANGE.value] == 1


def test_spat_t023_cpp_python_deprojection_and_covariance_parity() -> None:
    """SPAT-T023: Exact analytical parity with C++ `deproject_pixel_depth` and world covariance."""
    intr = CameraIntrinsics(fx=525.0, fy=525.0, cx=320.0, cy=240.0, width=640, height=480)
    cam = CameraModelContract(
        calibration_id=CalibrationId("cam0", 1),
        camera_frame=CoordinateFrameId.camera("cam0"),
        intrinsics=intr,
        distortion_model=DistortionModel.PINHOLE_IDEAL,
    )

    z_m, var_z, st_disp = stereo_disparity_to_depth_with_variance(
        disparity_px=31.5, fx_px=525.0, baseline_m=0.12, sigma_disparity_px=0.5
    )
    assert st_disp.ok
    assert abs(z_m - 2.0) < 1e-12
    expected_sigma_z = (4.0 / 63.0) * 0.5
    assert abs(var_z - expected_sigma_z**2) < 1e-12

    u, v = 425.0, 187.5
    res = deproject_pixel_with_covariance(
        u=u,
        v=v,
        depth_val=z_m,
        camera=cam,
        sigma_uv_px=0.5,
        sigma_z_m=math.sqrt(var_z),
    )
    assert res.valid
    xn = (u - 320.0) / 525.0
    yn = (v - 240.0) / 525.0
    np.testing.assert_allclose(res.point_xyz_m, [xn * 2.0, yn * 2.0, 2.0], atol=1e-12)

    # Analytical Jacobian J = [[Z/fx, 0, xn], [0, Z/fy, yn], [0, 0, 1]]
    J = np.array(
        [
            [2.0 / 525.0, 0.0, xn],
            [0.0, 2.0 / 525.0, yn],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    Sigma_uvz = np.diag([0.25, 0.25, var_z])
    expected_cov_c = J @ Sigma_uvz @ J.T
    np.testing.assert_allclose(res.covariance_3d.matrix, expected_cov_c, atol=1e-12)

    # World-frame transform + 6D pose covariance propagation
    T_W_C = Transform3D.from_rotation_vector(
        [0.1, -0.2, 0.3],
        [1.0, 2.0, 0.5],
        from_frame=cam.camera_frame,
        to_frame=CoordinateFrameId.world(),
    )
    pose_cov = Covariance6D.from_diagonal([0.01, 0.01, 0.01, 0.0004, 0.0004, 0.0004])
    p_w, cov_w, st_w = transform_point_and_covariance_to_world(
        res.point_xyz_m, res.covariance_3d, T_W_C, pose_cov
    )
    assert st_w.ok
    assert cov_w.validate_psd().ok
    assert np.trace(cov_w.matrix) > np.trace(res.covariance_3d.matrix)


def test_calibration_loader_save_load_and_3d_qa_visualization(tmp_path: Path) -> None:
    """Verifies CalibrationLoader JSON persistence, ImageSpec validation, and 3D axis + depth QA rendering."""
    scene = generate_synthetic_calibration_scene()
    json_path = tmp_path / "calibration_bundle.json"
    CalibrationLoader.save_file(scene.bundle, json_path)

    loaded = CalibrationLoader.load_file(json_path)
    assert loaded.validate().ok
    cam = loaded.get_camera("cam_left")
    assert cam is not None

    spec_ok = ImageSpec(width=640, height=480, channels=3)
    spec_bad = ImageSpec(width=1280, height=720, channels=3)
    assert CalibrationLoader.validate_camera_against_image(cam, spec_ok).ok
    assert not CalibrationLoader.validate_camera_against_image(cam, spec_bad).ok

    qa_rgb = render_spatial_axes_and_depth_qa(
        camera=cam,
        depth_map_m=scene.depth_map_m,
        T_camera_from_origin=scene.T_world_from_camera.inverse(),
    )
    assert qa_rgb.shape == (480, 640, 3)
    assert qa_rgb.dtype == np.uint8
    assert int(qa_rgb.max()) > 200
