#pragma once

#include <cstdint>
#include <cmath>
#include <array>
#include <algorithm>
#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/vision/contracts/spatial_contracts.hpp"

namespace stv::geometry3d {

/**
 * @brief Explicit reason codes when a depth or disparity sample is rejected (Planlama-19 Section 5.3 & SPAT-T004).
 */
enum class DepthRejectReason : uint8_t {
    None = 0,
    NonFinite,
    ZeroOrNegative,
    BelowMinRange,
    AboveMaxSaturation,
    InvalidDisparity,
    LowConfidence,
    UnscaledMonocular,
    InvalidIntrinsics,
    BehindCamera
};

/**
 * @brief Measurement convention for depth samples (Planlama-19 Section 5.3).
 */
enum class DepthSampleMode : uint8_t {
    ZDepthMeters = 0,
    RayRangeMeters = 1,
    RelativeInverseDepth = 2
};

/**
 * @brief Result of deprojecting a 2D pixel + depth into a 3D camera-frame point with covariance.
 */
struct DeprojectedPoint3D {
    stv::vision::Point3D<double> point_camera{0.0, 0.0, 0.0};
    stv::vision::Covariance3D covariance_camera{};
    DepthRejectReason reject_reason{DepthRejectReason::None};
    bool valid{false};
};

/**
 * @brief Validates a raw depth scalar against finiteness, sign, and sensor range bounds (SPAT-T004).
 */
[[nodiscard]] inline DepthRejectReason validate_depth_sample(
    double depth_m,
    double min_depth_m = 0.05,
    double max_depth_m = 100.0,
    double confidence = 1.0,
    double min_confidence = 0.0
) noexcept {
    if (!std::isfinite(depth_m) || !std::isfinite(confidence)) {
        return DepthRejectReason::NonFinite;
    }
    if (depth_m <= 0.0) {
        return DepthRejectReason::ZeroOrNegative;
    }
    if (depth_m < min_depth_m) {
        return DepthRejectReason::BelowMinRange;
    }
    if (depth_m > max_depth_m) {
        return DepthRejectReason::AboveMaxSaturation;
    }
    if (confidence < min_confidence) {
        return DepthRejectReason::LowConfidence;
    }
    return DepthRejectReason::None;
}

/**
 * @brief Converts rectified stereo disparity d = u_L - u_R into metric depth Z = (fx * b) / d
 * and propagates disparity variance sigma_d^2 into depth variance sigma_Z^2 = ((fx * b / d^2)^2) * sigma_d^2
 * (Planlama-19 Section 5.4).
 */
[[nodiscard]] inline DepthRejectReason stereo_disparity_to_depth_with_variance(
    double disparity_px,
    double fx_px,
    double baseline_m,
    double sigma_disparity_px,
    double& out_depth_m,
    double& out_sigma_depth_m,
    double min_disparity_px = 1e-4,
    double min_depth_m = 0.05,
    double max_depth_m = 100.0
) noexcept {
    out_depth_m = 0.0;
    out_sigma_depth_m = 0.0;
    if (!std::isfinite(disparity_px) || !std::isfinite(fx_px) ||
        !std::isfinite(baseline_m) || !std::isfinite(sigma_disparity_px)) {
        return DepthRejectReason::NonFinite;
    }
    if (fx_px <= 1e-6 || baseline_m <= 1e-6) {
        return DepthRejectReason::InvalidIntrinsics;
    }
    if (disparity_px <= min_disparity_px) {
        return DepthRejectReason::InvalidDisparity;
    }
    const double fb = fx_px * baseline_m;
    const double z = fb / disparity_px;
    const auto reason = validate_depth_sample(z, min_depth_m, max_depth_m);
    if (reason != DepthRejectReason::None) {
        return reason;
    }
    const double dz_dd = -fb / (disparity_px * disparity_px);
    out_depth_m = z;
    out_sigma_depth_m = std::abs(dz_dd) * std::max(0.0, sigma_disparity_px);
    return DepthRejectReason::None;
}

/**
 * @brief Deprojects a 2D pixel (u, v) and depth into 3D camera coordinates with analytical 3x3 covariance
 * propagation Sigma_P = J * diag(sigma_u^2, sigma_v^2, sigma_z^2) * J^T (Planlama-19 Section 5.3 & 5.6, SPAT-T003/T004).
 */
[[nodiscard]] inline DeprojectedPoint3D deproject_pixel_depth(
    double u,
    double v,
    double depth_value,
    const PinholeIntrinsics& K,
    DepthSampleMode mode = DepthSampleMode::ZDepthMeters,
    bool remove_distortion = false,
    bool is_fisheye = false,
    double sigma_u_px = 0.5,
    double sigma_v_px = 0.5,
    double sigma_depth_m = 0.01,
    double min_depth_m = 0.05,
    double max_depth_m = 100.0,
    double monocular_scale_anchor = 0.0
) noexcept {
    DeprojectedPoint3D out{};
    if (!K.is_valid()) {
        out.reject_reason = DepthRejectReason::InvalidIntrinsics;
        return out;
    }
    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(depth_value) ||
        !std::isfinite(sigma_u_px) || !std::isfinite(sigma_v_px) || !std::isfinite(sigma_depth_m)) {
        out.reject_reason = DepthRejectReason::NonFinite;
        return out;
    }

    double metric_depth = depth_value;
    if (mode == DepthSampleMode::RelativeInverseDepth) {
        if (!std::isfinite(monocular_scale_anchor) || monocular_scale_anchor <= 0.0) {
            out.reject_reason = DepthRejectReason::UnscaledMonocular;
            return out;
        }
        if (depth_value <= 1e-9) {
            out.reject_reason = DepthRejectReason::ZeroOrNegative;
            return out;
        }
        metric_depth = monocular_scale_anchor / depth_value;
    }

    const auto depth_check = validate_depth_sample(metric_depth, min_depth_m, max_depth_m);
    if (depth_check != DepthRejectReason::None) {
        out.reject_reason = depth_check;
        return out;
    }

    double xn = 0.0;
    double yn = 0.0;
    bool ok_norm = false;
    if (is_fisheye) {
        ok_norm = K.unproject_fisheye_normalized(u, v, xn, yn);
    } else {
        ok_norm = K.unproject_normalized(u, v, xn, yn, remove_distortion);
    }
    if (!ok_norm) {
        out.reject_reason = DepthRejectReason::BehindCamera;
        return out;
    }

    const double fx = static_cast<double>(K.fx);
    const double fy = static_cast<double>(K.fy);
    double z_cam = metric_depth;

    if (mode == DepthSampleMode::RayRangeMeters) {
        // Range distance r along unit ray: z_cam = r / sqrt(xn^2 + yn^2 + 1)
        const double ray_norm = std::sqrt(xn * xn + yn * yn + 1.0);
        z_cam = metric_depth / ray_norm;
    }

    out.point_camera.x = xn * z_cam;
    out.point_camera.y = yn * z_cam;
    out.point_camera.z = z_cam;

    // First-order Jacobian J = d(X, Y, Z) / d(u, v, Z)
    // J = [ Z/fx,   0,    xn ]
    //     [  0,   Z/fy,   yn ]
    //     [  0,     0,     1 ]
    const double j_00 = z_cam / fx;
    const double j_11 = z_cam / fy;
    const double var_u = std::max(0.0, sigma_u_px) * std::max(0.0, sigma_u_px);
    const double var_v = std::max(0.0, sigma_v_px) * std::max(0.0, sigma_v_px);
    const double var_z = std::max(0.0, sigma_depth_m) * std::max(0.0, sigma_depth_m);

    out.covariance_camera.data[0] = j_00 * j_00 * var_u + xn * xn * var_z;
    out.covariance_camera.data[1] = xn * yn * var_z;
    out.covariance_camera.data[2] = xn * var_z;

    out.covariance_camera.data[3] = out.covariance_camera.data[1];
    out.covariance_camera.data[4] = j_11 * j_11 * var_v + yn * yn * var_z;
    out.covariance_camera.data[5] = yn * var_z;

    out.covariance_camera.data[6] = out.covariance_camera.data[2];
    out.covariance_camera.data[7] = out.covariance_camera.data[5];
    out.covariance_camera.data[8] = var_z;
    out.covariance_camera.symmetrize();

    out.reject_reason = DepthRejectReason::None;
    out.valid = true;
    return out;
}

/**
 * @brief Transforms a camera-frame 3D point and its 3x3 covariance to the world frame,
 * incorporating the 6x6 camera pose covariance Sigma_pose = [Sigma_t, Sigma_t_phi; Sigma_phi_t, Sigma_phi]
 * (Planlama-19 Section 5.5, 5.6 & 31.5).
 *
 * Sigma_W = R * Sigma_C * R^T + Sigma_t + [-R * P_C]_x * Sigma_phi * [-R * P_C]_x^T
 */
[[nodiscard]] inline stv::vision::Status transform_point_with_pose_covariance(
    const stv::vision::Point3D<double>& point_camera,
    const stv::vision::Covariance3D& cov_camera,
    const stv::vision::Transform3D& T_world_from_camera,
    const stv::vision::Covariance6D& pose_covariance,
    stv::vision::Point3D<double>& out_point_world,
    stv::vision::Covariance3D& out_cov_world
) noexcept {
    auto tf_st = T_world_from_camera.validate_orthonormal();
    if (!tf_st.ok()) return tf_st;
    auto cov_c_st = cov_camera.validate_psd();
    if (!cov_c_st.ok()) return cov_c_st;
    auto cov_p_st = pose_covariance.validate_psd();
    if (!cov_p_st.ok()) return cov_p_st;

    out_point_world = T_world_from_camera.apply(point_camera);
    auto cov_rot_cam = T_world_from_camera.propagate_covariance(cov_camera);
    const auto cov_trans = pose_covariance.position_block();
    const auto cov_rot_pose = pose_covariance.rotation_block();

    // Let v = R * P_C; Jacobian with respect to small world-frame rotation perturbation is -[v]_x
    const auto& R = T_world_from_camera.R;
    const double vx = R[0] * point_camera.x + R[1] * point_camera.y + R[2] * point_camera.z;
    const double vy = R[3] * point_camera.x + R[4] * point_camera.y + R[5] * point_camera.z;
    const double vz = R[6] * point_camera.x + R[7] * point_camera.y + R[8] * point_camera.z;

    // Skew matrix J_phi = -[v]_x:
    // [  0,  vz, -vy ]
    // [ -vz,  0,  vx ]
    // [  vy, -vx,  0 ]
    const double J_phi[9] = {
         0.0,  vz, -vy,
        -vz,  0.0,  vx,
         vy, -vx,  0.0
    };

    double temp[9]{};
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            temp[r * 3 + c] = J_phi[r * 3 + 0] * cov_rot_pose.data[0 * 3 + c] +
                              J_phi[r * 3 + 1] * cov_rot_pose.data[1 * 3 + c] +
                              J_phi[r * 3 + 2] * cov_rot_pose.data[2 * 3 + c];
        }
    }

    double rot_contrib[9]{};
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            rot_contrib[r * 3 + c] = temp[r * 3 + 0] * J_phi[c * 3 + 0] +
                                     temp[r * 3 + 1] * J_phi[c * 3 + 1] +
                                     temp[r * 3 + 2] * J_phi[c * 3 + 2];
        }
    }

    for (size_t i = 0; i < 9; ++i) {
        out_cov_world.data[i] = cov_rot_cam.data[i] + cov_trans.data[i] + rot_contrib[i];
    }
    out_cov_world.symmetrize();
    return out_cov_world.validate_psd();
}

} // namespace stv::geometry3d
