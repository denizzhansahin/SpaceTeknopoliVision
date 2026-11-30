#include "test_framework.hpp"
#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/geometry3d/se3.hpp"
#include "stv/geometry3d/pnp_solver.hpp"
#include "stv/geometry3d/triangulation.hpp"
#include "stv/geometry3d/stereo_rectification.hpp"

#include <vector>
#include <cmath>

using namespace stv::geometry3d;

STV_TEST(Geometry3DTest, CameraIntrinsicsProjectionAndUnprojection) {
    PinholeIntrinsics intr(500.0f, 500.0f, 320.0f, 240.0f);

    float pt3d[3] = {1.0f, 0.5f, 2.0f};
    float pixel[2] = {0.0f, 0.0f};

    // u = 500 * (1/2) + 320 = 570
    // v = 500 * (0.5/2) + 240 = 365
    ASSERT_TRUE(intr.project(pt3d, pixel));
    ASSERT_NEAR(pixel[0], 570.0f, 1e-4f);
    ASSERT_NEAR(pixel[1], 365.0f, 1e-4f);

    // Unproject back to Z = 2.0
    float recovered[3] = {0.0f, 0.0f, 0.0f};
    intr.unproject(pixel[0], pixel[1], 2.0f, recovered);
    ASSERT_NEAR(recovered[0], 1.0f, 1e-4f);
    ASSERT_NEAR(recovered[1], 0.5f, 1e-4f);
    ASSERT_NEAR(recovered[2], 2.0f, 1e-4f);

    // Ray direction test: norm must be 1.0
    float ray[3];
    intr.ray_direction(pixel[0], pixel[1], ray);
    float ray_norm = std::sqrt(ray[0]*ray[0] + ray[1]*ray[1] + ray[2]*ray[2]);
    ASSERT_NEAR(ray_norm, 1.0f, 1e-5f);
}

STV_TEST(Geometry3DTest, CameraIntrinsicsDistortionModel) {
    PinholeIntrinsics intr(500.0f, 500.0f, 320.0f, 240.0f);
    intr.k1 = -0.1f; // Barrel distortion

    float pt3d[3] = {1.0f, 0.5f, 2.0f};
    float pixel_undist[2];
    float pixel_dist[2];

    ASSERT_TRUE(intr.project(pt3d, pixel_undist, false));
    ASSERT_TRUE(intr.project(pt3d, pixel_dist, true));

    // Distorted pixel should differ from pinhole projection
    ASSERT_TRUE(std::abs(pixel_dist[0] - pixel_undist[0]) > 0.1f);

    // Negative Z (behind camera) must fail gracefully
    float pt_behind[3] = {1.0f, 0.5f, -1.0f};
    ASSERT_TRUE(!intr.project(pt_behind, pixel_dist));
}

STV_TEST(Geometry3DTest, SE3CompositionAndInverse) {
    float R[9] = {
        0.0f, -1.0f, 0.0f,
        1.0f,  0.0f, 0.0f,
        0.0f,  0.0f, 1.0f
    };
    float t[3] = {1.0f, 2.0f, 3.0f};
    SE3 T = SE3::from_rot_trans(R, t);

    SE3 T_inv = T.inverse();
    SE3 T_id = T.compose(T_inv);

    // R should be identity
    ASSERT_NEAR(T_id.R[0], 1.0f, 1e-5f);
    ASSERT_NEAR(T_id.R[4], 1.0f, 1e-5f);
    ASSERT_NEAR(T_id.R[8], 1.0f, 1e-5f);
    ASSERT_NEAR(T_id.R[1], 0.0f, 1e-5f);

    // t should be zero
    ASSERT_NEAR(T_id.t[0], 0.0f, 1e-5f);
    ASSERT_NEAR(T_id.t[1], 0.0f, 1e-5f);
    ASSERT_NEAR(T_id.t[2], 0.0f, 1e-5f);
}

STV_TEST(Geometry3DTest, PnPSolverSyntheticCubeAccurate) {
    PinholeIntrinsics intr(800.0f, 800.0f, 320.0f, 240.0f);

    // 8 vertices of a 3D cube placed at Z = 4.0
    float pts3d[24] = {
        -0.5f, -0.5f, 3.5f,
         0.5f, -0.5f, 3.5f,
         0.5f,  0.5f, 3.5f,
        -0.5f,  0.5f, 3.5f,
        -0.5f, -0.5f, 4.5f,
         0.5f, -0.5f, 4.5f,
         0.5f,  0.5f, 4.5f,
        -0.5f,  0.5f, 4.5f
    };

    float pts2d[16];
    for (size_t i = 0; i < 8; ++i) {
        ASSERT_TRUE(intr.project(&pts3d[i * 3], &pts2d[i * 2], false));
    }

    auto sol = PnPSolver::solve_dlt(pts3d, pts2d, 8, intr);
    ASSERT_TRUE(sol.is_valid);
    ASSERT_EQ(sol.inlier_count, 8u);
    ASSERT_NEAR(sol.rmse_reprojection, 0.0f, 0.1f); // sub-pixel accuracy
}

STV_TEST(Geometry3DTest, PnPSolverDegenerateGuards) {
    PinholeIntrinsics intr(800.0f, 800.0f, 320.0f, 240.0f);

    // Test case 1: Insufficient points (< 4)
    float pts3d_few[9] = {0,0,1, 1,0,1, 0,1,1};
    float pts2d_few[6] = {320,240, 350,240, 320,260};
    auto sol_few = PnPSolver::solve_dlt(pts3d_few, pts2d_few, 3, intr);
    ASSERT_TRUE(!sol_few.is_valid);

    // Test case 2: Coincident points (all at same spot)
    float pts3d_coin[12] = {1,1,1, 1,1,1, 1,1,1, 1,1,1};
    float pts2d_coin[8]  = {320,240, 320,240, 320,240, 320,240};
    auto sol_coin = PnPSolver::solve_dlt(pts3d_coin, pts2d_coin, 4, intr);
    ASSERT_TRUE(!sol_coin.is_valid);
}

STV_TEST(Geometry3DTest, TriangulationDLTSyntheticPoint) {
    PinholeIntrinsics K(600.0f, 600.0f, 320.0f, 240.0f);

    // Camera 1 at origin
    SE3 T1 = SE3::identity();

    // Camera 2 translated by 0.1m along x-axis (baseline = 0.1m)
    float t2[3] = {-0.1f, 0.0f, 0.0f};
    SE3 T2 = SE3::from_rot_trans(SE3::identity().R.data(), t2);

    // Known 3D world point
    float X_true[3] = {0.05f, -0.02f, 2.0f};

    float p1[2], p2[2];
    float pt_c1[3], pt_c2[3];
    T1.transform_point(X_true, pt_c1);
    T2.transform_point(X_true, pt_c2);

    ASSERT_TRUE(K.project(pt_c1, p1));
    ASSERT_TRUE(K.project(pt_c2, p2));

    auto res = Triangulation::triangulate_dlt(p1, p2, K, T1, K, T2);
    ASSERT_TRUE(res.cheirality_passed);
    ASSERT_NEAR(res.point_3d[0], X_true[0], 1e-3f);
    ASSERT_NEAR(res.point_3d[1], X_true[1], 1e-3f);
    ASSERT_NEAR(res.point_3d[2], X_true[2], 1e-3f);
    ASSERT_NEAR(res.reproj_err1, 0.0f, 0.05f);
    ASSERT_NEAR(res.reproj_err2, 0.0f, 0.05f);
}

STV_TEST(Geometry3DTest, TriangulationCheiralityBehindCameraRejection) {
    PinholeIntrinsics K(600.0f, 600.0f, 320.0f, 240.0f);
    SE3 T1 = SE3::identity();
    float t2[3] = {-0.1f, 0.0f, 0.0f};
    SE3 T2 = SE3::from_rot_trans(SE3::identity().R.data(), t2);

    // Negative disparity (incompatible with positive depth)
    float p1[2] = {300.0f, 240.0f};
    float p2[2] = {350.0f, 240.0f}; // p2 > p1 causes negative disparity

    auto res = Triangulation::triangulate_dlt(p1, p2, K, T1, K, T2);
    ASSERT_TRUE(!res.cheirality_passed);
}

STV_TEST(Geometry3DTest, StereoDisparityAndEpipolarConstraint) {
    // Test Z = (f * b) / d
    float focal = 500.0f;
    float baseline = 0.1f; // 10 cm
    float disparity = 50.0f; // 50 pixels

    // Z = (500 * 0.1) / 50 = 1.0 meter
    float depth = disparity_to_depth(disparity, focal, baseline);
    ASSERT_NEAR(depth, 1.0f, 1e-5f);

    // Negative or degenerate disparity must yield 0.0f
    ASSERT_NEAR(disparity_to_depth(0.0f, focal, baseline), 0.0f, 1e-5f);
    ASSERT_NEAR(disparity_to_depth(-5.0f, focal, baseline), 0.0f, 1e-5f);

    // Epipolar constraint test:
    // Pure horizontal translation: t = [0.1, 0, 0], R = I
    float R[9] = {1,0,0, 0,1,0, 0,0,1};
    float t[3] = {0.1f, 0.0f, 0.0f};
    auto E = compute_essential_matrix(R, t);

    PinholeIntrinsics K1(500, 500, 320, 240);
    PinholeIntrinsics K2(500, 500, 320, 240);
    auto F = compute_fundamental_matrix(K1, K2, E.data());

    // Matching points along same epipolar line (same y=240, disparity=50 -> u1=350, u2=300)
    float pt1[2] = {350.0f, 240.0f};
    float pt2[2] = {300.0f, 240.0f};

    float epi_err = epipolar_error(pt1, pt2, F.data());
    ASSERT_NEAR(epi_err, 0.0f, 1e-5f);
}
