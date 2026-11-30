// core_cpp/include/stv/tracker/kalman_lapjv_tracker.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <ostream>
#include "stv/training/hungarian_matcher.hpp"

namespace stv::tracker {

enum class TrackState : uint8_t {
    Tentative = 0, // Newly born track, awaiting confirmation
    Confirmed = 1, // Stable confirmed track
    Lost      = 2, // Temporarily lost or occluded
    Deleted   = 3  // Marked for deletion
};

inline std::ostream& operator<<(std::ostream& os, TrackState s) {
    switch (s) {
        case TrackState::Tentative: return os << "Tentative";
        case TrackState::Confirmed: return os << "Confirmed";
        case TrackState::Lost:      return os << "Lost";
        case TrackState::Deleted:   return os << "Deleted";
        default:                    return os << "Unknown";
    }
}

struct DetectionObservation {
    float xc, yc, w, h;
    float score;
    int32_t class_id;
    std::vector<float> polygon_xy; // Optional: [x0, y0, x1, y1, ...]
};

struct TrackedObject {
    int64_t track_id = -1;
    int32_t class_id = 0;
    float xc = 0.0f, yc = 0.0f, w = 0.0f, h = 0.0f;
    float vx = 0.0f, vy = 0.0f; // Pixels per frame velocity vector
    float score = 0.0f;
    int32_t age = 0;
    int32_t hits = 0;
    int32_t time_since_update = 0;
    TrackState state = TrackState::Tentative;
    std::vector<float> polygon_xy;
};

/**
 * @brief 8-Dimensional Constant-Velocity State-Space Discrete Kalman Filter.
 *        State Vector x = [xc, yc, a, h, vx, vy, va, vh]^T in R^8.
 */
class KalmanFilter8D {
public:
    std::array<float, 8> x{};         // State vector [8]
    std::array<float, 64> P{};        // Error covariance matrix [8 x 8]

    static constexpr float kStdWeightPos = 1.0f / 20.0f;
    static constexpr float kStdWeightVel = 1.0f / 160.0f;
    static constexpr float kChi2Threshold95 = 9.4877f; // 4 degrees of freedom 95% Chi-Square threshold

    KalmanFilter8D() = default;

    void initiate(float xc, float yc, float w, float h) noexcept;
    void predict(float dt_scale, float cam_dx, float cam_dy) noexcept;
    void predict(float cam_dx = 0.0f, float cam_dy = 0.0f) noexcept {
        predict(1.0f, cam_dx, cam_dy);
    }
    bool compute_innovation_cholesky(std::array<float, 16>& L_out) const noexcept;
    float squared_mahalanobis_distance(float z_xc, float z_yc, float z_w, float z_h) const noexcept;
    void update(float z_xc, float z_yc, float z_w, float z_h) noexcept;
    void current_box(float& out_xc, float& out_yc, float& out_w, float& out_h) const noexcept;
};

/**
 * @brief Two-Stage Jonker-Volgenant (LAPJV) Multi-Object Tracker (STV-ByteTrack/BoT-SORT) with dynamic dt and stream isolation (Planlama-19 Phase 5).
 */
class STVMeldedTracker {
public:
    explicit STVMeldedTracker(
        float high_thresh = 0.45f,
        float low_thresh = 0.15f,
        int32_t max_age = 30,
        int32_t min_hits = 3,
        uint64_t stream_id = 1
    );

    std::vector<TrackedObject> step(
        const std::vector<DetectionObservation>& detections,
        float dt_scale,
        float cam_dx = 0.0f,
        float cam_dy = 0.0f
    );

    std::vector<TrackedObject> step(
        const std::vector<DetectionObservation>& detections,
        float cam_dx,
        float cam_dy
    ) {
        return step(detections, 1.0f, cam_dx, cam_dy);
    }

    std::vector<TrackedObject> step(
        const std::vector<DetectionObservation>& detections
    ) {
        return step(detections, 1.0f, 0.0f, 0.0f);
    }

    /**
     * @brief Degrades active tracks during low-quality frames (blur, lighting blast, or gap)
     * without immediately corrupting or terminating valid tracklets.
     */
    std::vector<TrackedObject> step_degraded(
        float degradation_factor = 0.80f,
        float dt_scale = 1.0f
    );

    static float compute_box_iou_and_nwd(
        float x1, float y1, float w1, float h1,
        float x2, float y2, float w2, float h2
    ) noexcept;

    size_t active_track_count() const noexcept { return tracks_.size(); }
    void clear() noexcept { tracks_.clear(); next_track_id_ = 1; }
    void reset(uint64_t new_stream_id = 0) noexcept {
        tracks_.clear();
        next_track_id_ = 1;
        if (new_stream_id != 0) {
            stream_id_ = new_stream_id;
        }
    }

    uint64_t stream_id() const noexcept { return stream_id_; }
    void set_stream_id(uint64_t id) noexcept { stream_id_ = id; }

private:
    struct InternalTrack {
        KalmanFilter8D kf;
        TrackedObject meta;
    };

    std::vector<InternalTrack> tracks_;
    int64_t next_track_id_ = 1;
    float high_thresh_ = 0.45f;
    float low_thresh_  = 0.15f;
    int32_t max_age_   = 30;
    int32_t min_hits_  = 3;
    uint64_t stream_id_ = 1;

    void update_matched_track(InternalTrack& trk, const DetectionObservation& det);
};

} // namespace stv::tracker
