#include "test_framework.hpp"
#include "stv/vision/contracts.hpp"
#include <cmath>
#include <limits>

using namespace stv::vision;

STV_TEST(SpatialContractsPhase1, SPAT_T001_IdentityTransformKnownPoint) {
    auto tf = Transform3D::identity(
        CoordinateFrameId::Camera(0),
        CoordinateFrameId::World(0),
        1000000LL
    );
    ASSERT_TRUE(tf.validate_orthonormal().ok());

    Point3D<double> p{1.25, -0.75, 3.5};
    auto p_out = tf.apply(p);
    ASSERT_NEAR(p_out.x, p.x, 1e-12);
    ASSERT_NEAR(p_out.y, p.y, 1e-12);
    ASSERT_NEAR(p_out.z, p.z, 1e-12);
}

STV_TEST(SpatialContractsPhase1, SPAT_T002_TransformComposeInverseAndFrameChecks) {
    // T_{W <- B} (from Body to World)
    Transform3D T_W_B;
    auto st1 = Transform3D::from_rotation_vector(
        0.0, 0.0, 1.5707963267948966, // +90 deg around Z
        10.0, 20.0, 5.0,
        CoordinateFrameId::Body(1),
        CoordinateFrameId::World(0),
        T_W_B,
        100LL
    );
    ASSERT_TRUE(st1.ok());
    ASSERT_TRUE(T_W_B.validate_orthonormal().ok());

    // T_{B <- C} (from Camera to Body)
    Transform3D T_B_C;
    auto st2 = Transform3D::from_rotation_vector(
        0.1, -0.2, 0.3,
        0.5, -0.1, 0.2,
        CoordinateFrameId::Camera(0),
        CoordinateFrameId::Body(1),
        T_B_C,
        200LL
    );
    ASSERT_TRUE(st2.ok());
    ASSERT_TRUE(T_B_C.validate_orthonormal().ok());

    // Valid composition: T_{W <- C} = T_{W <- B} * T_{B <- C}
    Transform3D T_W_C;
    auto st_comp = T_W_B.compose(T_B_C, T_W_C);
    ASSERT_TRUE(st_comp.ok());
    ASSERT_TRUE(T_W_C.from_frame == CoordinateFrameId::Camera(0));
    ASSERT_TRUE(T_W_C.to_frame == CoordinateFrameId::World(0));
    ASSERT_EQ(T_W_C.timestamp_ns, 200LL);
    ASSERT_TRUE(T_W_C.validate_orthonormal().ok());

    // Point transformed step-by-step vs composed transform
    Point3D<double> p_cam{1.0, 2.0, 4.0};
    auto p_body = T_B_C.apply(p_cam);
    auto p_world_step = T_W_B.apply(p_body);
    auto p_world_comp = T_W_C.apply(p_cam);

    ASSERT_NEAR(p_world_step.x, p_world_comp.x, 1e-12);
    ASSERT_NEAR(p_world_step.y, p_world_comp.y, 1e-12);
    ASSERT_NEAR(p_world_step.z, p_world_comp.z, 1e-12);

    // Inverse roundtrip: T_{C <- W} * T_{W <- C} = Identity(C <- C)
    auto T_C_W = T_W_C.inverse();
    ASSERT_TRUE(T_C_W.from_frame == CoordinateFrameId::World(0));
    ASSERT_TRUE(T_C_W.to_frame == CoordinateFrameId::Camera(0));

    auto p_cam_roundtrip = T_C_W.apply(p_world_comp);
    ASSERT_NEAR(p_cam_roundtrip.x, p_cam.x, 1e-11);
    ASSERT_NEAR(p_cam_roundtrip.y, p_cam.y, 1e-11);
    ASSERT_NEAR(p_cam_roundtrip.z, p_cam.z, 1e-11);

    // Invalid composition: T_{B <- C} * T_{W <- B} must fail with FrameMismatch
    Transform3D T_invalid;
    auto st_bad = T_B_C.compose(T_W_B, T_invalid);
    ASSERT_FALSE(st_bad.ok());
    ASSERT_EQ(static_cast<uint8_t>(st_bad.code), static_cast<uint8_t>(StatusCode::FrameMismatch));
}

STV_TEST(SpatialContractsPhase1, QuaternionDoubleCoverAndNearZeroReject) {
    Transform3D tf_pos, tf_neg;
    ASSERT_TRUE(Transform3D::from_quaternion(
        0.7071067811865476, 0.0, 0.7071067811865476, 0.0,
        1.0, 2.0, 3.0,
        CoordinateFrameId::Camera(0),
        CoordinateFrameId::World(0),
        tf_pos
    ).ok());

    // Double cover -q represents identical 3D rotation
    ASSERT_TRUE(Transform3D::from_quaternion(
        -0.7071067811865476, 0.0, -0.7071067811865476, 0.0,
        1.0, 2.0, 3.0,
        CoordinateFrameId::Camera(0),
        CoordinateFrameId::World(0),
        tf_neg
    ).ok());

    ASSERT_NEAR(tf_pos.geodesic_angle_rad(tf_neg), 0.0, 1e-7);

    // Near-zero quaternion must be rejected
    Transform3D tf_zero;
    auto st_zero = Transform3D::from_quaternion(
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        CoordinateFrameId::Camera(0),
        CoordinateFrameId::World(0),
        tf_zero
    );
    ASSERT_FALSE(st_zero.ok());
    ASSERT_EQ(static_cast<uint8_t>(st_zero.code), static_cast<uint8_t>(StatusCode::NumericFailure));
}

STV_TEST(SpatialContractsPhase1, Covariance3DAnd6DPsdValidation) {
    auto cov3 = Covariance3D::isotropic(0.05);
    ASSERT_TRUE(cov3.validate_psd().ok());

    // Non-symmetric covariance rejected
    Covariance3D cov3_asym = cov3;
    cov3_asym.data[1] = 0.25;
    cov3_asym.data[3] = -0.25;
    ASSERT_FALSE(cov3_asym.validate_psd().ok());

    // Negative variance rejected
    Covariance3D cov3_neg = cov3;
    cov3_neg.data[0] = -0.1;
    ASSERT_FALSE(cov3_neg.validate_psd().ok());

    // Covariance6D PSD check
    auto cov6 = Covariance6D::diagonal(0.01, 0.01, 0.02, 0.001, 0.001, 0.002);
    ASSERT_TRUE(cov6.validate_psd().ok());

    Covariance6D cov6_bad = cov6;
    cov6_bad.data[5 * 6 + 5] = -1.0;
    ASSERT_FALSE(cov6_bad.validate_psd().ok());
}

STV_TEST(SpatialContractsPhase1, TrackIdStreamIsolationAndEntitySeparation) {
    TrackId t_stream1{StreamId{1}, 42};
    TrackId t_stream2{StreamId{2}, 42};
    TrackId t_stream1_same{StreamId{1}, 42};

    ASSERT_TRUE(t_stream1 == t_stream1_same);
    ASSERT_TRUE(t_stream1 != t_stream2);

    EntityId ent_a{1001};
    EntityId ent_b{1002};
    ASSERT_TRUE(ent_a != ent_b);
    ASSERT_TRUE(CoordinateFrameId::Object(ent_a) != CoordinateFrameId::Object(ent_b));
}

STV_TEST(SpatialContractsPhase1, CameraModelResolutionValidationAndPoseGating) {
    CameraModelSpec cam;
    cam.calibration_id = CalibrationId{1, 1};
    cam.width = 1280;
    cam.height = 720;
    cam.intrinsics = stv::geometry3d::PinholeIntrinsics(600.0f, 600.0f, 640.0f, 360.0f);
    ASSERT_TRUE(cam.validate().ok());

    ImageSpec matching_img;
    matching_img.width = 1280;
    matching_img.height = 720;
    matching_img.format = PixelFormat::RGB8;
    ASSERT_TRUE(cam.validate_for_image_spec(matching_img).ok());

    // Resolution mismatch without recalibration must fail
    ImageSpec resized_img = matching_img;
    resized_img.width = 640;
    resized_img.height = 360;
    auto st_res = cam.validate_for_image_spec(resized_img);
    ASSERT_FALSE(st_res.ok());
    ASSERT_EQ(static_cast<uint8_t>(st_res.code), static_cast<uint8_t>(StatusCode::CalibrationInvalid));

    // PoseEstimate mapping usability gate
    PoseEstimate pose;
    pose.frame_key = FrameKey{SessionId{1}, StreamId{1}, 10, 1000000000LL};
    pose.T_world_from_camera = Transform3D::identity(
        CoordinateFrameId::Camera(0),
        CoordinateFrameId::World(0),
        1000000000LL
    );
    pose.covariance = Covariance6D::diagonal(0.01, 0.01, 0.01, 0.001, 0.001, 0.001);
    pose.tracking_status = TrackingStatus::Tracking;
    pose.scale_status = ScaleStatus::MetricConfirmed;

    ASSERT_TRUE(pose.is_usable_for_mapping());
    ASSERT_TRUE(pose.is_fresh(1200000000LL, 500000000LL));
    ASSERT_FALSE(pose.is_fresh(2000000000LL, 500000000LL));

    // Lost or unscaled pose cannot be used for metric mapping
    pose.tracking_status = TrackingStatus::Lost;
    ASSERT_FALSE(pose.is_usable_for_mapping());

    pose.tracking_status = TrackingStatus::Tracking;
    pose.scale_status = ScaleStatus::RelativeUnscaled;
    ASSERT_FALSE(pose.is_usable_for_mapping());
}
