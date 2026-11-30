"""Unit tests for SpaceTeknopoliVision 3D Geometry and Camera Calibration subsystem.

Tests cover:
- CameraIntrinsics pinhole projection, distortion modeling, and unprojection rays
- Pose3D (SE3) composition, inversion, quaternions, and angle-axis vectors
- Perspective-n-Point (PnP) solver accuracy, Huber robust loss, and degeneracy guards
- Multi-view linear DLT triangulation and strict cheirality verification
- Stereo disparity-to-depth, Essential and Fundamental matrices, and epipolar errors
- Multi-view planar camera calibration recovering intrinsics and RMS reprojection
"""

import numpy as np
import pytest

from spaceteknopolivision.geometry3d.camera_model import CameraIntrinsics
from spaceteknopolivision.geometry3d.pose3d import Pose3D
from spaceteknopolivision.geometry3d.pnp import solve_pnp, PnPSolution
from spaceteknopolivision.geometry3d.triangulation import (
    triangulate_point_dlt,
    triangulate_points,
    TriangulationResult
)
from spaceteknopolivision.geometry3d.stereo import (
    StereoCamera,
    disparity_to_depth,
    depth_to_disparity,
    skew_symmetric,
    essential_matrix_from_pose,
    fundamental_matrix,
    epipolar_error
)
from spaceteknopolivision.geometry3d.calibration import (
    CameraCalibrator,
    generate_planar_grid,
    estimate_homography
)


def test_camera_intrinsics_projection_unprojection():
    """Verify pinhole projection, unprojection, and K matrix inversion."""
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720)
    K = intr.as_matrix()
    K_inv = intr.inv_matrix()

    # K * K_inv = I
    np.testing.assert_allclose(K @ K_inv, np.eye(3), atol=1e-10)

    # Known 3D point in front of camera
    pt3d = np.array([0.5, -0.3, 2.5], dtype=np.float64)
    proj, ok = intr.project(pt3d)
    assert ok is True

    # Expected u = 1000 * (0.5 / 2.5) + 640 = 200 + 640 = 840
    # Expected v = 1000 * (-0.3 / 2.5) + 360 = -120 + 360 = 240
    assert abs(proj[0] - 840.0) < 1e-6
    assert abs(proj[1] - 240.0) < 1e-6

    # Unproject back at depth 2.5
    unproj = intr.unproject(proj, depth=2.5)
    np.testing.assert_allclose(unproj, pt3d, atol=1e-6)

    # Unit ray direction
    ray = intr.ray_direction(proj)
    assert abs(np.linalg.norm(ray) - 1.0) < 1e-6
    # Ray must be collinear with pt3d
    cos_sim = np.dot(ray, pt3d) / (np.linalg.norm(ray) * np.linalg.norm(pt3d))
    assert abs(cos_sim - 1.0) < 1e-6

    # Non-positive depth guard
    _, ok_neg = intr.project(np.array([1.0, 1.0, -1.0]))
    assert ok_neg is False


def test_camera_distortion_forward_backward():
    """Verify radial and tangential lens distortion forward and inverse mapping."""
    intr = CameraIntrinsics(
        fx=800.0, fy=800.0, cx=320.0, cy=240.0,
        k1=-0.1, k2=0.01, p1=0.001, p2=0.001
    )
    assert intr.has_distortion() is True

    pt3d = np.array([0.2, 0.15, 1.5], dtype=np.float64)
    proj_dist, ok = intr.project(pt3d, apply_distortion=True)
    assert ok is True

    # Invert distortion via unproject
    unproj = intr.unproject(proj_dist, depth=1.5, remove_distortion=True)
    np.testing.assert_allclose(unproj, pt3d, atol=1e-3)


def test_se3_composition_inverse_quaternion():
    """Verify SE(3) pose algebra, composition, inverse, and quaternion representation."""
    # Rotation about Y axis by 45 degrees
    angle = np.pi / 4.0
    R = np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)]
    ], dtype=np.float64)
    t = np.array([0.5, -0.2, 1.0], dtype=np.float64)

    pose = Pose3D.from_rot_trans(R, t)
    pose_inv = pose.inverse()

    # Composition with inverse should yield identity
    composed = pose.compose(pose_inv)
    np.testing.assert_allclose(composed.rotation, np.eye(3), atol=1e-7)
    np.testing.assert_allclose(composed.translation, np.zeros(3), atol=1e-7)

    # Point transformation roundtrip
    pt = np.array([1.2, -0.8, 3.4], dtype=np.float64)
    pt_trans = pose.transform_point(pt)
    pt_back = pose_inv.transform_point(pt_trans)
    np.testing.assert_allclose(pt_back, pt, atol=1e-7)

    # Quaternion roundtrip
    q = pose.as_quaternion()
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6
    pose_q = Pose3D.from_quaternion(q, t)
    np.testing.assert_allclose(pose_q.rotation, R, atol=1e-6)

    # Rotation vector roundtrip
    rvec = pose.to_rotation_vector()
    pose_rvec = Pose3D.from_rotation_vector(rvec, t)
    np.testing.assert_allclose(pose_rvec.rotation, R, atol=1e-6)


def test_pnp_solver_synthetic_cube():
    """Verify PnP solver achieves sub-pixel accuracy on 3D cube vertices."""
    intr = CameraIntrinsics(fx=800.0, fy=800.0, cx=320.0, cy=240.0)

    # 8 cube corners in world coordinates
    cube_3d = np.array([
        [-0.5, -0.5, -0.5],
        [ 0.5, -0.5, -0.5],
        [ 0.5,  0.5, -0.5],
        [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5],
        [ 0.5, -0.5,  0.5],
        [ 0.5,  0.5,  0.5],
        [-0.5,  0.5,  0.5]
    ], dtype=np.float64)

    # True camera pose: translated by [0, 0, 4.0]
    R_true = np.eye(3, dtype=np.float64)
    t_true = np.array([0.0, 0.0, 4.0], dtype=np.float64)
    T_cw_true = Pose3D(rotation=R_true, translation=t_true)

    # Project to 2D
    pts_cam = T_cw_true.transform_points(cube_3d)
    pts_2d = np.zeros((8, 2), dtype=np.float64)
    for i in range(8):
        proj, ok = intr.project(pts_cam[i])
        assert ok is True
        pts_2d[i] = proj

    sol = solve_pnp(cube_3d, pts_2d, intr)
    assert sol.is_valid is True
    assert sol.inlier_count == 8
    assert sol.rmse_reprojection < 0.1  # sub-pixel RMSE

    # Verify recovered pose matches ground truth
    np.testing.assert_allclose(sol.pose.rotation, R_true, atol=1e-3)
    np.testing.assert_allclose(sol.pose.translation, t_true, atol=1e-3)


def test_pnp_solver_degeneracies_and_outliers():
    """Verify PnP handles degeneracies and filters outliers with Huber loss."""
    intr = CameraIntrinsics(fx=800.0, fy=800.0, cx=320.0, cy=240.0)

    # Case 1: Insufficient points (< 4)
    sol_few = solve_pnp(np.zeros((3, 3)), np.zeros((3, 2)), intr)
    assert sol_few.is_valid is False

    # Case 2: Coincident points (zero spatial variance)
    coin_3d = np.ones((6, 3))
    coin_2d = np.ones((6, 2)) * 100.0
    sol_coin = solve_pnp(coin_3d, coin_2d, intr)
    assert sol_coin.is_valid is False

    # Case 3: Outlier robustness: 8 true points + 2 gross outliers
    cube_3d = np.array([
        [-0.5, -0.5, 3.5], [ 0.5, -0.5, 3.5], [ 0.5,  0.5, 3.5], [-0.5,  0.5, 3.5],
        [-0.5, -0.5, 4.5], [ 0.5, -0.5, 4.5], [ 0.5,  0.5, 4.5], [-0.5,  0.5, 4.5],
        [ 2.0,  2.0, 4.0], [-2.0, -2.0, 4.0]
    ], dtype=np.float64)

    pts_2d = np.zeros((10, 2), dtype=np.float64)
    for i in range(8):
        proj, _ = intr.project(cube_3d[i])
        pts_2d[i] = proj
    # Add gross noise to 2 outlier points
    pts_2d[8] = [10.0, 10.0]
    pts_2d[9] = [600.0, 400.0]

    sol_robust = solve_pnp(cube_3d, pts_2d, intr, robust_loss="huber", huber_delta=2.0)
    assert sol_robust.is_valid is True
    assert sol_robust.inlier_count >= 8


def test_triangulation_dlt_synthetic():
    """Verify two-view linear DLT triangulation recovers 3D metric position."""
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)

    # Cam 1 at origin
    T1 = Pose3D.identity()

    # Cam 2 translated along x by -0.1m (baseline = 0.1m)
    T2 = Pose3D.from_rot_trans(np.eye(3), np.array([-0.1, 0.0, 0.0]))

    # Known 3D world point
    X_true = np.array([0.05, -0.02, 2.0], dtype=np.float64)

    pt_c1 = T1.transform_point(X_true)
    pt_c2 = T2.transform_point(X_true)

    p1, ok1 = intr.project(pt_c1)
    p2, ok2 = intr.project(pt_c2)
    assert ok1 and ok2

    res = triangulate_point_dlt(p1, p2, T1, T2, intr, intr)
    assert res.cheirality_passed is True
    np.testing.assert_allclose(res.point_3d, X_true, atol=1e-3)
    assert res.reproj_err1 < 0.05
    assert res.reproj_err2 < 0.05


def test_triangulation_cheirality_rejection():
    """Verify points behind cameras are strictly rejected by cheirality test."""
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    T1 = Pose3D.identity()
    T2 = Pose3D.from_rot_trans(np.eye(3), np.array([-0.1, 0.0, 0.0]))

    # Contrived pixels with negative disparity (causes negative depth)
    p1 = np.array([300.0, 240.0])
    p2 = np.array([350.0, 240.0])

    res = triangulate_point_dlt(p1, p2, T1, T2, intr, intr)
    assert res.cheirality_passed is False


def test_stereo_disparity_depth_conversions():
    """Verify disparity-to-depth and depth-to-disparity formulas and bounds."""
    f = 500.0
    b = 0.1  # 10 cm baseline
    d = 50.0

    # Z = (500 * 0.1) / 50 = 1.0 meter
    z = disparity_to_depth(d, f, b)
    assert abs(z - 1.0) < 1e-6

    # Depth back to disparity
    d_back = depth_to_disparity(z, f, b)
    assert abs(d_back - 50.0) < 1e-6

    # Non-positive disparity safeguard
    assert disparity_to_depth(0.0, f, b) == 0.0
    assert disparity_to_depth(-5.0, f, b) == 0.0

    # Array broadcasting
    disp_arr = np.array([10.0, 25.0, 50.0, 0.0, -2.0])
    depth_arr = disparity_to_depth(disp_arr, f, b)
    assert abs(depth_arr[0] - 5.0) < 1e-5
    assert abs(depth_arr[1] - 2.0) < 1e-5
    assert abs(depth_arr[2] - 1.0) < 1e-5
    assert depth_arr[3] == 0.0
    assert depth_arr[4] == 0.0


def test_epipolar_geometry_essential_fundamental():
    """Verify Essential and Fundamental matrices satisfy epipolar constraint."""
    intr_L = CameraIntrinsics(fx=700.0, fy=700.0, cx=320.0, cy=240.0)
    intr_R = CameraIntrinsics(fx=700.0, fy=700.0, cx=320.0, cy=240.0)

    # Relative pose of right camera wrt left camera
    angle = 0.05
    R_rel = np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)]
    ])
    t_rel = np.array([-0.12, 0.01, 0.0])
    pose_rel = Pose3D(rotation=R_rel, translation=t_rel)

    E = essential_matrix_from_pose(pose_rel)
    F = fundamental_matrix(intr_L, intr_R, E)

    # Known 3D point in left camera frame
    pt_L = np.array([0.1, -0.05, 1.8], dtype=np.float64)
    pt_R = pose_rel.transform_point(pt_L)

    p_L, ok_L = intr_L.project(pt_L)
    p_R, ok_R = intr_R.project(pt_R)
    assert ok_L and ok_R

    err = epipolar_error(p_L, p_R, F)
    assert err < 1e-4


def test_camera_calibrator_planar_grid():
    """Verify multi-view planar calibration recovers camera focal lengths."""
    grid_3d = generate_planar_grid(rows=5, cols=7, square_size=0.03)

    intr_true = CameraIntrinsics(
        fx=800.0, fy=800.0, cx=640.0, cy=360.0,
        width=1280, height=720
    )

    # Synthesize 3 camera views with varying orientations
    angles = [0.0, 0.15, -0.15]
    translations = [
        [0.0, 0.0, 1.2],
        [-0.1, 0.05, 1.3],
        [0.1, -0.05, 1.1]
    ]

    calibrator = CameraCalibrator(image_width=1280, image_height=720)

    for i in range(3):
        a = angles[i]
        R = np.array([
            [np.cos(a), 0.0, np.sin(a)],
            [0.0, 1.0, 0.0],
            [-np.sin(a), 0.0, np.cos(a)]
        ])
        t = np.array(translations[i])
        pose = Pose3D(rotation=R, translation=t)

        pts_c = pose.transform_points(grid_3d)
        pts_img = np.zeros((grid_3d.shape[0], 2), dtype=np.float64)
        for p_idx in range(grid_3d.shape[0]):
            proj, ok = intr_true.project(pts_c[p_idx])
            assert ok is True
            pts_img[p_idx] = proj

        calibrator.add_view(grid_3d, pts_img)

    calib_intr, rms = calibrator.calibrate(estimate_distortion=False, max_iters=20)
    assert rms < 0.5  # sub-pixel calibration RMS
    # Estimated focal length within 5% of true 800
    assert abs(calib_intr.fx - 800.0) / 800.0 < 0.05
    assert abs(calib_intr.fy - 800.0) / 800.0 < 0.05
