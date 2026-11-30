#include "stv/slam/visual_odometry.hpp"
#include <cstring>
#include <limits>

namespace stv::slam {

VisualOdometry::VisualOdometry(VOConfig config) noexcept
    : config_(config) {
    reset();
}

void VisualOdometry::reset() noexcept {
    current_status_ = stv::vision::TrackingStatus::Initializing;
    last_pose_ = stv::vision::Transform3D::identity(
        stv::vision::CoordinateFrameId::Camera(0),
        stv::vision::CoordinateFrameId::World(0)
    );
    last_keyframe_pose_ = last_pose_;
    keyframes_.clear();
    consecutive_lost_frames_ = 0;
    next_keyframe_id_ = 1;
    prev_features_2d_.clear();
    prev_landmarks_3d_.clear();
}

float VisualOdometry::compute_gradient_variance(
    const uint8_t* gray,
    uint32_t width,
    uint32_t height
) noexcept {
    if (!gray || width < 4 || height < 4) {
        return 0.0f;
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    size_t count = 0;

    // Central difference sampling across image interior with stride 2
    for (uint32_t y = 1; y < height - 1; y += 2) {
        const uint32_t row_idx = y * width;
        for (uint32_t x = 1; x < width - 1; x += 2) {
            const int dx = static_cast<int>(gray[row_idx + x + 1]) - static_cast<int>(gray[row_idx + x - 1]);
            const int dy = static_cast<int>(gray[row_idx + width + x]) - static_cast<int>(gray[row_idx - width + x]);
            const double mag = std::sqrt(static_cast<double>(dx * dx + dy * dy));
            sum += mag;
            sum_sq += mag * mag;
            count++;
        }
    }

    if (count == 0) return 0.0f;
    const double mean = sum / count;
    const double variance = (sum_sq / count) - (mean * mean);
    return static_cast<float>(std::max(0.0, variance));
}

void VisualOdometry::extract_grid_features(
    const uint8_t* gray,
    uint32_t width,
    uint32_t height,
    std::vector<float>& out_points_2d,
    uint32_t max_features
) noexcept {
    out_points_2d.clear();
    if (!gray || width < 16 || height < 16) {
        return;
    }

    const uint32_t grid_cols = 8;
    const uint32_t grid_rows = 8;
    const uint32_t cell_w = width / grid_cols;
    const uint32_t cell_h = height / grid_rows;

    for (uint32_t gy = 0; gy < grid_rows; ++gy) {
        for (uint32_t gx = 0; gx < grid_cols; ++gx) {
            const uint32_t min_x = std::max(1u, gx * cell_w);
            const uint32_t max_x = std::min(width - 2, (gx + 1) * cell_w);
            const uint32_t min_y = std::max(1u, gy * cell_h);
            const uint32_t max_y = std::min(height - 2, (gy + 1) * cell_h);

            int best_score = 0;
            uint32_t best_u = 0, best_v = 0;

            for (uint32_t y = min_y; y < max_y; ++y) {
                const uint32_t row_idx = y * width;
                for (uint32_t x = min_x; x < max_x; ++x) {
                    const int dx = static_cast<int>(gray[row_idx + x + 1]) - static_cast<int>(gray[row_idx + x - 1]);
                    const int dy = static_cast<int>(gray[row_idx + width + x]) - static_cast<int>(gray[row_idx - width + x]);
                    const int score = dx * dx + dy * dy;
                    if (score > best_score) {
                        best_score = score;
                        best_u = x;
                        best_v = y;
                    }
                }
            }

            if (best_score > 50) {
                out_points_2d.push_back(static_cast<float>(best_u));
                out_points_2d.push_back(static_cast<float>(best_v));
                if (out_points_2d.size() >= max_features * 2) {
                    return;
                }
            }
        }
    }
}

VisualOdometryResult VisualOdometry::process_frame(
    const uint8_t* image_gray,
    const float* depth_m,
    uint32_t width,
    uint32_t height,
    const stv::vision::FrameKey& frame_key,
    const stv::geometry3d::PinholeIntrinsics& intrinsics
) noexcept {
    VisualOdometryResult res;
    res.pose_estimate.frame_key = frame_key;
    res.pose_estimate.scale_status = (depth_m != nullptr)
        ? stv::vision::ScaleStatus::MetricConfirmed
        : stv::vision::ScaleStatus::RelativeUnscaled;

    if (!image_gray || width < 16 || height < 16) {
        current_status_ = stv::vision::TrackingStatus::Failed;
        res.pose_estimate.tracking_status = current_status_;
        res.failure_reason = "invalid_input_dimensions_or_null_image";
        return res;
    }

    // 1. Doku varyansı hesaplama (SPAT-T013: Textureless Wall Detection)
    const float grad_var = compute_gradient_variance(image_gray, width, height);
    res.gradient_variance = grad_var;

    if (grad_var < config_.textureless_gradient_variance_thresh) {
        // SPAT-T013: Textureless wall detected!
        // Immediately pause mapping, transition to Lost/Degraded, inflate covariance, and preserve last pose
        consecutive_lost_frames_++;
        current_status_ = (consecutive_lost_frames_ > 1)
            ? stv::vision::TrackingStatus::Lost
            : stv::vision::TrackingStatus::Degraded;

        res.pose_estimate.tracking_status = current_status_;
        res.pose_estimate.T_world_from_camera = last_pose_;
        const double p_var = config_.default_covariance_pos * config_.lost_covariance_inflation;
        const double r_var = config_.default_covariance_rot * config_.lost_covariance_inflation;
        res.pose_estimate.covariance = stv::vision::Covariance6D::diagonal(
            p_var, p_var, p_var, r_var, r_var, r_var
        );
        res.failure_reason = "SPAT_T013_textureless_wall_gradient_variance_below_threshold";
        return res;
    }

    // 2. Feature detection & tracking
    std::vector<float> curr_features_2d;
    extract_grid_features(image_gray, width, height, curr_features_2d, 80);
    const size_t num_detected = curr_features_2d.size() / 2;

    if (current_status_ == stv::vision::TrackingStatus::Initializing ||
        keyframes_.empty()) {
        if (num_detected < config_.min_features) {
            current_status_ = stv::vision::TrackingStatus::Initializing;
            res.pose_estimate.tracking_status = current_status_;
            res.failure_reason = "insufficient_initial_features";
            return res;
        }

        // Establish world coordinate origin
        last_pose_ = stv::vision::Transform3D::identity(
            stv::vision::CoordinateFrameId::Camera(0),
            stv::vision::CoordinateFrameId::World(0),
            frame_key.capture_timestamp_ns
        );
        last_keyframe_pose_ = last_pose_;
        current_status_ = stv::vision::TrackingStatus::Tracking;
        consecutive_lost_frames_ = 0;

        // Build 3D landmarks if depth is available
        prev_features_2d_ = curr_features_2d;
        prev_landmarks_3d_.clear();
        if (depth_m != nullptr) {
            for (size_t i = 0; i < num_detected; ++i) {
                const float u = curr_features_2d[i * 2 + 0];
                const float v = curr_features_2d[i * 2 + 1];
                const uint32_t px = static_cast<uint32_t>(std::clamp(u, 0.0f, static_cast<float>(width - 1)));
                const uint32_t py = static_cast<uint32_t>(std::clamp(v, 0.0f, static_cast<float>(height - 1)));
                const float z = depth_m[py * width + px];
                if (z > 0.1f && z < 20.0f && std::isfinite(z)) {
                    const float x = (u - intrinsics.cx) * z / intrinsics.fx;
                    const float y = (v - intrinsics.cy) * z / intrinsics.fy;
                    prev_landmarks_3d_.push_back(x);
                    prev_landmarks_3d_.push_back(y);
                    prev_landmarks_3d_.push_back(z);
                } else {
                    prev_landmarks_3d_.push_back(0.0f);
                    prev_landmarks_3d_.push_back(0.0f);
                    prev_landmarks_3d_.push_back(1.0f);
                }
            }
        }

        // Create initial keyframe
        Keyframe kf;
        kf.keyframe_id = next_keyframe_id_++;
        kf.frame_key = frame_key;
        kf.pose_world_from_camera = last_pose_;
        kf.landmarks_3d = prev_landmarks_3d_;
        kf.features_2d = prev_features_2d_;
        keyframes_.push_back(kf);
        res.is_keyframe = true;

        res.pose_estimate.tracking_status = current_status_;
        res.pose_estimate.T_world_from_camera = last_pose_;
        res.pose_estimate.covariance = stv::vision::Covariance6D::diagonal(
            config_.default_covariance_pos, config_.default_covariance_pos, config_.default_covariance_pos,
            config_.default_covariance_rot, config_.default_covariance_rot, config_.default_covariance_rot
        );
        res.pose_estimate.inlier_count = static_cast<uint32_t>(num_detected);
        res.pose_estimate.inlier_ratio = 1.0f;
        return res;
    }

    // 3. Pose estimation from 3D-2D correspondences (PnP Solver)
    if (!prev_landmarks_3d_.empty() && prev_landmarks_3d_.size() / 3 >= 4 && num_detected >= 4) {
        const size_t n_pairs = std::min(prev_landmarks_3d_.size() / 3, num_detected);
        auto pnp_sol = stv::geometry3d::PnPSolver::solve_dlt(
            prev_landmarks_3d_.data(),
            curr_features_2d.data(),
            n_pairs,
            intrinsics,
            2.0f
        );

        if (pnp_sol.is_valid &&
            pnp_sol.inlier_count >= config_.min_inliers_tracking &&
            pnp_sol.rmse_reprojection <= config_.max_reprojection_rmse_px) {
            // High confidence TRACKING
            current_status_ = stv::vision::TrackingStatus::Tracking;
            consecutive_lost_frames_ = 0;

            const auto se3_wc = pnp_sol.pose_cw.inverse();
            last_pose_ = stv::vision::Transform3D::from_se3(
                se3_wc,
                stv::vision::CoordinateFrameId::Camera(0),
                stv::vision::CoordinateFrameId::World(0),
                frame_key.capture_timestamp_ns
            );

            // Keyframe selection check
            const double dx = last_pose_.t[0] - last_keyframe_pose_.t[0];
            const double dy = last_pose_.t[1] - last_keyframe_pose_.t[1];
            const double dz = last_pose_.t[2] - last_keyframe_pose_.t[2];
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            if (dist >= config_.keyframe_translation_m) {
                Keyframe kf;
                kf.keyframe_id = next_keyframe_id_++;
                kf.frame_key = frame_key;
                kf.pose_world_from_camera = last_pose_;
                kf.landmarks_3d = prev_landmarks_3d_;
                kf.features_2d = curr_features_2d;
                keyframes_.push_back(kf);
                last_keyframe_pose_ = last_pose_;
                res.is_keyframe = true;
            }

            res.pose_estimate.tracking_status = current_status_;
            res.pose_estimate.T_world_from_camera = last_pose_;
            res.pose_estimate.covariance = stv::vision::Covariance6D::diagonal(
                config_.default_covariance_pos, config_.default_covariance_pos, config_.default_covariance_pos,
                config_.default_covariance_rot, config_.default_covariance_rot, config_.default_covariance_rot
            );
            res.pose_estimate.inlier_count = static_cast<uint32_t>(pnp_sol.inlier_count);
            res.pose_estimate.inlier_ratio = static_cast<float>(pnp_sol.inlier_count) / static_cast<float>(n_pairs);
            res.pose_estimate.reprojection_rmse_px = pnp_sol.rmse_reprojection;
            return res;
        } else if (pnp_sol.inlier_count >= config_.min_inliers_degraded) {
            // Low inlier count -> DEGRADED
            current_status_ = stv::vision::TrackingStatus::Degraded;
            consecutive_lost_frames_ = 0;
            res.pose_estimate.tracking_status = current_status_;
            res.pose_estimate.T_world_from_camera = last_pose_;
            const double p_var = config_.default_covariance_pos * 10.0;
            const double r_var = config_.default_covariance_rot * 10.0;
            res.pose_estimate.covariance = stv::vision::Covariance6D::diagonal(
                p_var, p_var, p_var, r_var, r_var, r_var
            );
            res.pose_estimate.inlier_count = static_cast<uint32_t>(pnp_sol.inlier_count);
            res.pose_estimate.inlier_ratio = static_cast<float>(pnp_sol.inlier_count) / static_cast<float>(n_pairs);
            res.pose_estimate.reprojection_rmse_px = pnp_sol.rmse_reprojection;
            res.failure_reason = "pnp_inliers_in_degraded_range";
            return res;
        }
    }

    // 4. Tracking failure -> LOST
    consecutive_lost_frames_++;
    current_status_ = stv::vision::TrackingStatus::Lost;
    res.pose_estimate.tracking_status = current_status_;
    res.pose_estimate.T_world_from_camera = last_pose_;
    const double p_var = config_.default_covariance_pos * config_.lost_covariance_inflation;
    const double r_var = config_.default_covariance_rot * config_.lost_covariance_inflation;
    res.pose_estimate.covariance = stv::vision::Covariance6D::diagonal(
        p_var, p_var, p_var, r_var, r_var, r_var
    );
    res.failure_reason = "insufficient_inliers_tracking_lost";
    return res;
}

} // namespace stv::slam
