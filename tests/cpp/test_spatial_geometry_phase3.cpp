#include "test_framework.hpp"
#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/geometry3d/depth_deprojection.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace stv::geometry3d;
using namespace stv::vision;

STV_TEST(SpatialGeometryPhase3, SPAT_T003_ProjectUnprojectRoundTripPinholeAndBrownConrady) {
    // 1. Pinhole ideal
    PinholeIntrinsics intr_ideal(525.0f, 525.0f, 320.0f, 240.0f);
    ASSERT_TRUE(intr_ideal.is_valid());
    ASSERT_FALSE(intr_ideal.has_distortion());

    // 2. Brown-Conrady radial-tangential
    PinholeIntrinsics intr_bc(525.0f, 520.0f, 318.5f, 241.2f);
    intr_bc.k1 = -0.08f;
    intr_bc.k2 = 0.025f;
    intr_bc.p1 = 0.0008f;
    intr_bc.p2 = -0.0006f;
    intr_bc.k3 = -0.005f;
    ASSERT_TRUE(intr_bc.is_valid());
    ASSERT_TRUE(intr_bc.has_distortion());

    // 3. Kannala-Brandt fisheye
    PinholeIntrinsics intr_fe(480.0f, 480.0f, 320.0f, 240.0f);
    intr_fe.k1 = -0.04f;
    intr_fe.k2 = 0.012f;
    intr_fe.k3 = -0.003f;
    intr_fe.k4 = 0.0005f;
    ASSERT_TRUE(intr_fe.is_valid());
    ASSERT_TRUE(intr_fe.has_distortion());

    std::vector<std::array<float, 3>> test_points = {
        {0.0f, 0.0f, 2.5f},
        {0.45f, -0.32f, 2.2f},
        {-0.60f, 0.50f, 3.8f},
        {0.85f, 0.65f, 4.2f},
        {-0.35f, -0.45f, 1.9f}
    };

    for (const auto& p : test_points) {
        // Ideal pinhole round-trip
        float uv_i[2]{};
        ASSERT_TRUE(intr_ideal.project(p.data(), uv_i, false));
        float p_rec_i[3]{};
        intr_ideal.unproject(uv_i[0], uv_i[1], p[2], p_rec_i);
        ASSERT_NEAR(p_rec_i[0], p[0], 1e-5f);
        ASSERT_NEAR(p_rec_i[1], p[1], 1e-5f);
        ASSERT_NEAR(p_rec_i[2], p[2], 1e-5f);

        // Brown-Conrady round-trip via unproject_normalized(..., remove_distortion=true)
        float uv_bc[2]{};
        ASSERT_TRUE(intr_bc.project(p.data(), uv_bc, true));
        double xn_bc = 0.0, yn_bc = 0.0;
        ASSERT_TRUE(intr_bc.unproject_normalized(uv_bc[0], uv_bc[1], xn_bc, yn_bc, true));
        float p_rec_bc[3] = {
            static_cast<float>(xn_bc * p[2]),
            static_cast<float>(yn_bc * p[2]),
            p[2]
        };
        float uv_bc2[2]{};
        ASSERT_TRUE(intr_bc.project(p_rec_bc, uv_bc2, true));
        double px_err_bc = std::hypot(uv_bc2[0] - uv_bc[0], uv_bc2[1] - uv_bc[1]);
        ASSERT_TRUE(px_err_bc < 1e-3);

        // Kannala-Brandt fisheye round-trip
        float uv_fe[2]{};
        ASSERT_TRUE(intr_fe.project_fisheye(p.data(), uv_fe));
        double xn_fe = 0.0, yn_fe = 0.0;
        ASSERT_TRUE(intr_fe.unproject_fisheye_normalized(uv_fe[0], uv_fe[1], xn_fe, yn_fe));
        float p_rec_fe[3] = {
            static_cast<float>(xn_fe * p[2]),
            static_cast<float>(yn_fe * p[2]),
            p[2]
        };
        float uv_fe2[2]{};
        ASSERT_TRUE(intr_fe.project_fisheye(p_rec_fe, uv_fe2));
        double px_err_fe = std::hypot(uv_fe2[0] - uv_fe[0], uv_fe2[1] - uv_fe[1]);
        ASSERT_TRUE(px_err_fe < 1e-3);
    }
}

STV_TEST(SpatialGeometryPhase3, SPAT_T005_IntrinsicsScaleAndCropInvariance) {
    PinholeIntrinsics orig(600.0f, 600.0f, 320.0f, 240.0f);
    orig.k1 = -0.06f;
    orig.k2 = 0.015f;
    orig.p1 = 0.0005f;
    orig.p2 = -0.0004f;
    orig.k3 = -0.002f;

    const float crop_left = 40.0f;
    const float crop_top = 30.0f;
    const float sx = 0.5f;
    const float sy = 0.5f;
    PinholeIntrinsics adapted = orig.scale_and_crop(sx, sy, crop_left, crop_top);

    ASSERT_NEAR(adapted.fx, 300.0f, 1e-6f);
    ASSERT_NEAR(adapted.fy, 300.0f, 1e-6f);
    ASSERT_NEAR(adapted.cx, (320.0f - 40.0f) * 0.5f, 1e-6f);
    ASSERT_NEAR(adapted.cy, (240.0f - 30.0f) * 0.5f, 1e-6f);

    float p_cam[3] = {0.25f, -0.18f, 2.4f};
    float uv_orig[2]{};
    ASSERT_TRUE(orig.project(p_cam, uv_orig, true));

    float uv_adap[2]{};
    ASSERT_TRUE(adapted.project(p_cam, uv_adap, true));

    ASSERT_NEAR(uv_adap[0], (uv_orig[0] - crop_left) * sx, 1e-4f);
    ASSERT_NEAR(uv_adap[1], (uv_orig[1] - crop_top) * sy, 1e-4f);

    double xn_o = 0.0, yn_o = 0.0;
    double xn_a = 0.0, yn_a = 0.0;
    ASSERT_TRUE(orig.unproject_normalized(uv_orig[0], uv_orig[1], xn_o, yn_o, true));
    ASSERT_TRUE(adapted.unproject_normalized(uv_adap[0], uv_adap[1], xn_a, yn_a, true));
    ASSERT_NEAR(xn_o, xn_a, 1e-6);
    ASSERT_NEAR(yn_o, yn_a, 1e-6);
}

STV_TEST(SpatialGeometryPhase3, SPAT_T004_DepthValidationAndExplicitRejectionReasons) {
    PinholeIntrinsics intr(525.0f, 525.0f, 320.0f, 240.0f);

    // 1. NaN depth -> NonFinite
    auto out_nan = deproject_pixel_depth(
        320.0, 240.0, std::numeric_limits<double>::quiet_NaN(), intr
    );
    ASSERT_FALSE(out_nan.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_nan.reject_reason), static_cast<uint8_t>(DepthRejectReason::NonFinite));

    // 2. Inf depth -> NonFinite
    auto out_inf = deproject_pixel_depth(
        320.0, 240.0, std::numeric_limits<double>::infinity(), intr
    );
    ASSERT_FALSE(out_inf.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_inf.reject_reason), static_cast<uint8_t>(DepthRejectReason::NonFinite));

    // 3. Zero / negative depth -> ZeroOrNegative
    auto out_zero = deproject_pixel_depth(320.0, 240.0, 0.0, intr);
    ASSERT_FALSE(out_zero.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_zero.reject_reason), static_cast<uint8_t>(DepthRejectReason::ZeroOrNegative));

    auto out_neg = deproject_pixel_depth(320.0, 240.0, -1.5, intr);
    ASSERT_FALSE(out_neg.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_neg.reject_reason), static_cast<uint8_t>(DepthRejectReason::ZeroOrNegative));

    // 4. Below min range / Above max saturation
    auto out_min = deproject_pixel_depth(
        320.0, 240.0, 0.01, intr,
        DepthSampleMode::ZDepthMeters, false, false, 0.5, 0.5, 0.02, 0.05, 80.0
    );
    ASSERT_FALSE(out_min.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_min.reject_reason), static_cast<uint8_t>(DepthRejectReason::BelowMinRange));

    auto out_max = deproject_pixel_depth(
        320.0, 240.0, 120.0, intr,
        DepthSampleMode::ZDepthMeters, false, false, 0.5, 0.5, 0.02, 0.05, 80.0
    );
    ASSERT_FALSE(out_max.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_max.reject_reason), static_cast<uint8_t>(DepthRejectReason::AboveMaxSaturation));

    // 5. Unscaled relative depth -> UnscaledMonocular
    auto out_rel = deproject_pixel_depth(
        320.0, 240.0, 2.5, intr,
        DepthSampleMode::RelativeInverseDepth, false, false, 0.5, 0.5, 0.02, 0.05, 80.0, 0.0
    );
    ASSERT_FALSE(out_rel.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_rel.reject_reason), static_cast<uint8_t>(DepthRejectReason::UnscaledMonocular));

    // 6. Valid metric depth -> valid point & PSD covariance
    auto out_ok = deproject_pixel_depth(
        425.0, 187.5, 2.0, intr,
        DepthSampleMode::ZDepthMeters, false, false, 0.5, 0.5, 0.02
    );
    ASSERT_TRUE(out_ok.valid);
    ASSERT_EQ(static_cast<uint8_t>(out_ok.reject_reason), static_cast<uint8_t>(DepthRejectReason::None));
    ASSERT_TRUE(out_ok.covariance_camera.validate_psd().ok());
    ASSERT_NEAR(out_ok.point_camera.x, (425.0 - 320.0) / 525.0 * 2.0, 1e-12);
    ASSERT_NEAR(out_ok.point_camera.y, (187.5 - 240.0) / 525.0 * 2.0, 1e-12);
    ASSERT_NEAR(out_ok.point_camera.z, 2.0, 1e-12);
}

STV_TEST(SpatialGeometryPhase3, StereoDisparityAndWorldPoseCovariancePropagation) {
    double z_m = 0.0, sigma_z = 0.0;
    auto reason = stereo_disparity_to_depth_with_variance(31.5, 525.0, 0.12, 0.5, z_m, sigma_z);
    ASSERT_EQ(static_cast<uint8_t>(reason), static_cast<uint8_t>(DepthRejectReason::None));
    ASSERT_NEAR(z_m, (525.0 * 0.12) / 31.5, 1e-12); // 2.0 m
    double expected_sigma_z = (4.0 / 63.0) * 0.5;
    ASSERT_NEAR(sigma_z, expected_sigma_z, 1e-12);

    PinholeIntrinsics intr(525.0f, 525.0f, 320.0f, 240.0f);
    auto cam_frame = CoordinateFrameId::Camera(0);
    auto world_frame = CoordinateFrameId::World(0);
    auto pt_c = deproject_pixel_depth(
        425.0, 187.5, z_m, intr,
        DepthSampleMode::ZDepthMeters, false, false, 0.5, 0.5, sigma_z
    );
    ASSERT_TRUE(pt_c.valid);

    Transform3D T_W_C;
    ASSERT_TRUE(Transform3D::from_rotation_vector(
        0.1, -0.2, 0.3,
        1.0, 2.0, 0.5,
        cam_frame, world_frame, T_W_C
    ).ok());

    Covariance6D pose_cov = Covariance6D::diagonal(0.01, 0.01, 0.01, 0.0004, 0.0004, 0.0004);
    Point3D<double> p_w{};
    Covariance3D cov_w{};
    auto st_w = transform_point_with_pose_covariance(
        pt_c.point_camera, pt_c.covariance_camera, T_W_C, pose_cov, p_w, cov_w
    );
    ASSERT_TRUE(st_w.ok());
    ASSERT_TRUE(cov_w.validate_psd().ok());

    double trace_c = pt_c.covariance_camera.data[0] + pt_c.covariance_camera.data[4] + pt_c.covariance_camera.data[8];
    double trace_w = cov_w.data[0] + cov_w.data[4] + cov_w.data[8];
    ASSERT_TRUE(trace_w > trace_c);
}
