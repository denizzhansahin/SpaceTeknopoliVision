#pragma once

#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/geometry3d/pnp_solver.hpp"
#include "stv/vision/contracts/spatial_contracts.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace stv::slam {

/**
 * @brief Tolerances, gating thresholds, and keyframe criteria for Visual Odometry (Planlama-19 Section 6).
 */
struct VOConfig {
    uint32_t min_features{10};
    uint32_t min_inliers_tracking{12};
    uint32_t min_inliers_degraded{5};
    float max_reprojection_rmse_px{3.0f};
    float keyframe_translation_m{0.20f};
    float keyframe_angle_rad{0.2618f}; // ~15 degrees
    float textureless_gradient_variance_thresh{5.0f}; // SPAT-T013
    float default_covariance_pos{0.001f};
    float default_covariance_rot{0.0001f};
    float lost_covariance_inflation{100.0f};
};

/**
 * @brief Representation of a preserved spatial keyframe for loop closure and relocalization.
 */
struct Keyframe {
    uint64_t keyframe_id{0};
    stv::vision::FrameKey frame_key{};
    stv::vision::Transform3D pose_world_from_camera{};
    std::vector<float> landmarks_3d{}; // 3 floats per point (X, Y, Z world)
    std::vector<float> features_2d{};  // 2 floats per point (u, v image)
};

/**
 * @brief Output container for visual odometry processing on a single frame.
 */
struct VisualOdometryResult {
    stv::vision::PoseEstimate pose_estimate{};
    bool is_keyframe{false};
    float gradient_variance{0.0f};
    std::string failure_reason{};
};

/**
 * @brief C++20 Visual Odometry engine with Tracking State Machine and SPAT-T013 textureless gating.
 */
class VisualOdometry {
public:
    explicit VisualOdometry(VOConfig config = {}) noexcept;

    /**
     * @brief Resets the internal state to Initializing with zero keyframes.
     */
    void reset() noexcept;

    /**
     * @brief Processes an incoming frame packet (grayscale image + optional depth).
     *
     * @param image_gray Raw 8-bit grayscale pixel array (width * height bytes).
     * @param depth_m Optional float depth array in meters (width * height floats, nullptr if monocular).
     * @param width Image width in pixels.
     * @param height Image height in pixels.
     * @param frame_key Unique frame identifier and timestamp.
     * @param intrinsics Pinhole camera intrinsic parameters.
     * @return VisualOdometryResult containing uncertainty-aware PoseEstimate and tracking health.
     */
    VisualOdometryResult process_frame(
        const uint8_t* image_gray,
        const float* depth_m,
        uint32_t width,
        uint32_t height,
        const stv::vision::FrameKey& frame_key,
        const stv::geometry3d::PinholeIntrinsics& intrinsics
    ) noexcept;

    [[nodiscard]] stv::vision::TrackingStatus current_status() const noexcept {
        return current_status_;
    }

    [[nodiscard]] const std::vector<Keyframe>& keyframes() const noexcept {
        return keyframes_;
    }

    [[nodiscard]] const VOConfig& config() const noexcept {
        return config_;
    }

    /**
     * @brief Computes spatial gradient variance across the grayscale image (Planlama-19 SPAT-T013).
     * Low variance indicates a textureless wall, uniform surface, or severe occlusion.
     */
    static float compute_gradient_variance(
        const uint8_t* gray,
        uint32_t width,
        uint32_t height
    ) noexcept;

    /**
     * @brief Extracts high-contrast corner candidates distributed across a grid.
     */
    static void extract_grid_features(
        const uint8_t* gray,
        uint32_t width,
        uint32_t height,
        std::vector<float>& out_points_2d,
        uint32_t max_features = 80
    ) noexcept;

private:
    VOConfig config_;
    stv::vision::TrackingStatus current_status_{stv::vision::TrackingStatus::Initializing};
    stv::vision::Transform3D last_pose_{};
    stv::vision::Transform3D last_keyframe_pose_{};
    std::vector<Keyframe> keyframes_{};
    uint32_t consecutive_lost_frames_{0};
    uint64_t next_keyframe_id_{1};

    // Cached previous frame features for tracking
    std::vector<float> prev_features_2d_{};
    std::vector<float> prev_landmarks_3d_{};
};

} // namespace stv::slam
