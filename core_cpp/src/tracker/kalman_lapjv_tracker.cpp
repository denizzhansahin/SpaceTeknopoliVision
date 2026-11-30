// core_cpp/src/tracker/kalman_lapjv_tracker.cpp
#include "stv/tracker/kalman_lapjv_tracker.hpp"

namespace stv::tracker {

void KalmanFilter8D::initiate(float xc, float yc, float w, float h) noexcept {
    const float safe_h = std::max(1.0f, h);
    const float a = w / safe_h;
    x = {xc, yc, a, safe_h, 0.0f, 0.0f, 0.0f, 0.0f};

    P.fill(0.0f);
    const float p_pos = 2.0f * kStdWeightPos * safe_h;
    const float p_vel = 10.0f * kStdWeightVel * safe_h;

    const std::array<float, 8> diag_std = {
        p_pos, p_pos, 1e-2f, p_pos,
        p_vel, p_vel, 1e-5f, p_vel
    };
    for (int i = 0; i < 8; ++i) {
        P[i * 8 + i] = diag_std[i] * diag_std[i];
    }
}

void KalmanFilter8D::predict(float dt_scale, float cam_dx, float cam_dy) noexcept {
    const float dt = std::max(0.01f, dt_scale);
    // x_{k|k-1} = F(dt) * x_{k-1} + camera motion compensation
    x[0] += x[4] * dt + cam_dx;
    x[1] += x[5] * dt + cam_dy;
    x[2] += x[6] * dt;
    x[3] = std::max(1.0f, x[3] + x[7] * dt);

    const float h = x[3];
    const float q_pos = kStdWeightPos * h * dt;
    const float q_vel = kStdWeightVel * h * std::sqrt(dt);
    const std::array<float, 8> q_diag = {
        q_pos * q_pos, q_pos * q_pos, 1e-4f * dt, q_pos * q_pos,
        q_vel * q_vel, q_vel * q_vel, 1e-10f * dt, q_vel * q_vel
    };

    // F(dt) * P * F(dt)^T analytical block expansion
    std::array<float, 64> P_new = P;
    const float dt2 = dt * dt;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            P_new[i * 8 + j] = P[i * 8 + j] + dt * P[(i + 4) * 8 + j]
                             + dt * P[i * 8 + (j + 4)] + dt2 * P[(i + 4) * 8 + (j + 4)];
            P_new[i * 8 + (j + 4)] = P[i * 8 + (j + 4)] + dt * P[(i + 4) * 8 + (j + 4)];
            P_new[(i + 4) * 8 + j] = P[(i + 4) * 8 + j] + dt * P[(i + 4) * 8 + (j + 4)];
        }
    }
    for (int i = 0; i < 8; ++i) {
        P_new[i * 8 + i] += q_diag[i];
    }
    P = P_new;
}

bool KalmanFilter8D::compute_innovation_cholesky(std::array<float, 16>& L_out) const noexcept {
    const float h = std::max(1.0f, x[3]);
    const float r_pos = kStdWeightPos * h;
    const std::array<float, 4> r_diag = {
        r_pos * r_pos, r_pos * r_pos, 1e-2f, r_pos * r_pos
    };

    std::array<float, 16> S{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            S[i * 4 + j] = P[i * 8 + j];
        }
        S[i * 4 + i] += r_diag[i];
    }

    L_out.fill(0.0f);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = S[i * 4 + j];
            for (int k = 0; k < j; ++k) {
                sum -= L_out[i * 4 + k] * L_out[j * 4 + k];
            }
            if (i == j) {
                if (sum <= 1e-7f) return false;
                L_out[i * 4 + j] = std::sqrt(sum);
            } else {
                L_out[i * 4 + j] = sum / L_out[j * 4 + j];
            }
        }
    }
    return true;
}

float KalmanFilter8D::squared_mahalanobis_distance(float z_xc, float z_yc, float z_w, float z_h) const noexcept {
    std::array<float, 16> L{};
    if (!compute_innovation_cholesky(L)) return 1e6f;

    const float safe_h = std::max(1.0f, z_h);
    const std::array<float, 4> y = {
        z_xc - x[0],
        z_yc - x[1],
        (z_w / safe_h) - x[2],
        safe_h - x[3]
    };

    // Solve L * u = y via forward substitution
    std::array<float, 4> u{};
    for (int i = 0; i < 4; ++i) {
        float sum = y[i];
        for (int k = 0; k < i; ++k) {
            sum -= L[i * 4 + k] * u[k];
        }
        u[i] = sum / L[i * 4 + i];
    }
    return u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3];
}

void KalmanFilter8D::update(float z_xc, float z_yc, float z_w, float z_h) noexcept {
    std::array<float, 16> L{};
    if (!compute_innovation_cholesky(L)) return;

    // Invert S via Cholesky L * L^T
    std::array<float, 16> S_inv{};
    for (int col = 0; col < 4; ++col) {
        std::array<float, 4> u{};
        for (int i = 0; i < 4; ++i) {
            float sum = (i == col) ? 1.0f : 0.0f;
            for (int k = 0; k < i; ++k) sum -= L[i * 4 + k] * u[k];
            u[i] = sum / L[i * 4 + i];
        }
        for (int i = 3; i >= 0; --i) {
            float sum = u[i];
            for (int k = i + 1; k < 4; ++k) sum -= L[k * 4 + i] * S_inv[k * 4 + col];
            S_inv[i * 4 + col] = sum / L[i * 4 + i];
        }
    }

    // Kalman Gain K = P * H^T * S^-1  (Shape: [8 x 4])
    std::array<float, 32> K{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += P[i * 8 + k] * S_inv[k * 4 + j];
            }
            K[i * 4 + j] = sum;
        }
    }

    const float safe_h = std::max(1.0f, z_h);
    const std::array<float, 4> y = {
        z_xc - x[0],
        z_yc - x[1],
        (z_w / safe_h) - x[2],
        safe_h - x[3]
    };

    // State update: x = x + K * y
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            x[i] += K[i * 4 + j] * y[j];
        }
    }
    x[3] = std::max(1.0f, x[3]);

    // Joseph Stabilized Covariance Update: P = (I - KH) * P * (I - KH)^T + K * R * K^T
    // First calculate I_KH = (I - K*H)
    std::array<float, 64> I_KH{};
    for (int i = 0; i < 8; ++i) {
        I_KH[i * 8 + i] = 1.0f;
        for (int j = 0; j < 4; ++j) {
            I_KH[i * 8 + j] -= K[i * 4 + j];
        }
    }

    // Temp = I_KH * P
    std::array<float, 64> temp{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                sum += I_KH[i * 8 + k] * P[k * 8 + j];
            }
            temp[i * 8 + j] = sum;
        }
    }

    // P_new = Temp * I_KH^T
    std::array<float, 64> P_new{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                sum += temp[i * 8 + k] * I_KH[j * 8 + k];
            }
            P_new[i * 8 + j] = sum;
        }
    }

    // Add K * R * K^T
    const float r_pos = kStdWeightPos * safe_h;
    const std::array<float, 4> r_diag = {
        r_pos * r_pos, r_pos * r_pos, 1e-2f, r_pos * r_pos
    };
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            float krk = 0.0f;
            for (int k = 0; k < 4; ++k) {
                krk += K[i * 4 + k] * r_diag[k] * K[j * 4 + k];
            }
            P_new[i * 8 + j] += krk;
        }
    }

    P = P_new;
}

void KalmanFilter8D::current_box(float& out_xc, float& out_yc, float& out_w, float& out_h) const noexcept {
    out_xc = x[0];
    out_yc = x[1];
    out_h  = std::max(1.0f, x[3]);
    out_w  = std::max(1.0f, x[2] * out_h);
}

// -------------------------------------------------------------------------
// STVMeldedTracker Implementation
// -------------------------------------------------------------------------

STVMeldedTracker::STVMeldedTracker(
    float high_thresh,
    float low_thresh,
    int32_t max_age,
    int32_t min_hits,
    uint64_t stream_id
) : high_thresh_(high_thresh),
    low_thresh_(low_thresh),
    max_age_(max_age),
    min_hits_(min_hits),
    stream_id_(stream_id) {}

float STVMeldedTracker::compute_box_iou_and_nwd(
    float x1, float y1, float w1, float h1,
    float x2, float y2, float w2, float h2
) noexcept {
    const float ax1 = x1 - 0.5f * w1, ay1 = y1 - 0.5f * h1;
    const float ax2 = x1 + 0.5f * w1, ay2 = y1 + 0.5f * h1;
    const float bx1 = x2 - 0.5f * w2, by1 = y2 - 0.5f * h2;
    const float bx2 = x2 + 0.5f * w2, by2 = y2 + 0.5f * h2;

    const float iw = std::max(0.0f, std::min(ax2, bx2) - std::max(ax1, bx1));
    const float ih = std::max(0.0f, std::min(ay2, by2) - std::max(ay1, by1));
    const float inter = iw * ih;
    const float uni = w1 * h1 + w2 * h2 - inter + 1e-6f;
    const float iou = inter / uni;

    const float dx = x1 - x2, dy = y1 - y2;
    const float dw = w1 - w2, dh = h1 - h2;
    const float w2_dist = std::sqrt(dx * dx + dy * dy + 0.25f * (dw * dw + dh * dh) + 1e-6f);
    const float norm_scale = std::max(16.0f, 0.5f * (w1 + h1 + w2 + h2));
    const float nwd = std::exp(-w2_dist / norm_scale);

    return 0.5f * iou + 0.5f * nwd;
}

std::vector<TrackedObject> STVMeldedTracker::step(
    const std::vector<DetectionObservation>& detections,
    float dt_scale,
    float cam_dx,
    float cam_dy
) {
    // 1. Predict all current tracks with camera motion compensation and measured dt_scale
    for (auto& trk : tracks_) {
        trk.kf.predict(dt_scale, cam_dx, cam_dy);
        trk.kf.current_box(trk.meta.xc, trk.meta.yc, trk.meta.w, trk.meta.h);
        trk.meta.vx = trk.kf.x[4];
        trk.meta.vy = trk.kf.x[5];
        trk.meta.age++;
        trk.meta.time_since_update++;
    }

    // 2. Partition detections into high and low confidence sets
    std::vector<size_t> high_dets, low_dets;
    for (size_t i = 0; i < detections.size(); ++i) {
        if (detections[i].score >= high_thresh_) high_dets.push_back(i);
        else if (detections[i].score >= low_thresh_) low_dets.push_back(i);
    }

    std::vector<uint8_t> track_matched(tracks_.size(), 0);
    std::vector<uint8_t> high_det_matched(high_dets.size(), 0);

    // 3. STAGE 1: Active Tracks <-> High-Confidence Detections (LAPJV)
    if (!tracks_.empty() && !high_dets.empty()) {
        const int64_t T = static_cast<int64_t>(tracks_.size());
        const int64_t D = static_cast<int64_t>(high_dets.size());
        const int64_t Q_dim = std::max(T, D);
        std::vector<float> cost_mat(Q_dim * D, 100.0f);

        for (int64_t i = 0; i < T; ++i) {
            for (int64_t j = 0; j < D; ++j) {
                const auto& det = detections[high_dets[j]];
                if (tracks_[i].meta.class_id != det.class_id) {
                    cost_mat[i * D + j] = 1e4f;
                    continue;
                }
                const float maha_sq = tracks_[i].kf.squared_mahalanobis_distance(det.xc, det.yc, det.w, det.h);
                if (maha_sq > KalmanFilter8D::kChi2Threshold95 * 2.5f) {
                    cost_mat[i * D + j] = 1e4f;
                    continue;
                }
                const float geom_sim = compute_box_iou_and_nwd(
                    tracks_[i].meta.xc, tracks_[i].meta.yc, tracks_[i].meta.w, tracks_[i].meta.h,
                    det.xc, det.yc, det.w, det.h
                );
                cost_mat[i * D + j] = 0.25f * (maha_sq / KalmanFilter8D::kChi2Threshold95) + 0.75f * (1.0f - geom_sim);
            }
        }

        auto match = stv::training::solve_rectangular_jonker_volgenant(cost_mat.data(), Q_dim, D);
        for (size_t k = 0; k < match.query_indices.size(); ++k) {
            int64_t t_idx = match.query_indices[k];
            int64_t d_idx = match.gt_indices[k];
            if (t_idx < T && cost_mat[t_idx * D + d_idx] < 0.85f) {
                const auto& det = detections[high_dets[d_idx]];
                update_matched_track(tracks_[t_idx], det);
                track_matched[t_idx] = 1;
                high_det_matched[d_idx] = 1;
            }
        }
    }

    // 4. STAGE 2: Unmatched Tracks <-> Low-Confidence Detections (Occlusion Recovery)
    std::vector<size_t> rem_tracks;
    for (size_t i = 0; i < tracks_.size(); ++i) {
        if (!track_matched[i]) rem_tracks.push_back(i);
    }

    if (!rem_tracks.empty() && !low_dets.empty()) {
        const int64_t R = static_cast<int64_t>(rem_tracks.size());
        const int64_t L = static_cast<int64_t>(low_dets.size());
        const int64_t Q_dim = std::max(R, L);
        std::vector<float> cost_mat(Q_dim * L, 100.0f);

        for (int64_t i = 0; i < R; ++i) {
            const auto& trk = tracks_[rem_tracks[i]];
            for (int64_t j = 0; j < L; ++j) {
                const auto& det = detections[low_dets[j]];
                if (trk.meta.class_id != det.class_id) continue;
                const float sim = compute_box_iou_and_nwd(
                    trk.meta.xc, trk.meta.yc, trk.meta.w, trk.meta.h,
                    det.xc, det.yc, det.w, det.h
                );
                cost_mat[i * L + j] = 1.0f - sim;
            }
        }

        auto match = stv::training::solve_rectangular_jonker_volgenant(cost_mat.data(), Q_dim, L);
        for (size_t k = 0; k < match.query_indices.size(); ++k) {
            int64_t r_idx = match.query_indices[k];
            int64_t l_idx = match.gt_indices[k];
            if (r_idx < R && cost_mat[r_idx * L + l_idx] < 0.65f) {
                size_t orig_t = rem_tracks[r_idx];
                update_matched_track(tracks_[orig_t], detections[low_dets[l_idx]]);
                track_matched[orig_t] = 1;
            }
        }
    }

    // 5. Initiate new tracks from unmatched high-confidence detections
    for (size_t j = 0; j < high_dets.size(); ++j) {
        if (!high_det_matched[j]) {
            const auto& det = detections[high_dets[j]];
            InternalTrack new_trk{};
            new_trk.kf.initiate(det.xc, det.yc, det.w, det.h);
            new_trk.meta.track_id = next_track_id_++;
            new_trk.meta.class_id = det.class_id;
            new_trk.meta.xc = det.xc; new_trk.meta.yc = det.yc;
            new_trk.meta.w = det.w;   new_trk.meta.h = det.h;
            new_trk.meta.score = det.score;
            new_trk.meta.age = 1;
            new_trk.meta.hits = 1;
            new_trk.meta.time_since_update = 0;
            new_trk.meta.state = (min_hits_ <= 1) ? TrackState::Confirmed : TrackState::Tentative;
            new_trk.meta.polygon_xy = det.polygon_xy;
            tracks_.push_back(std::move(new_trk));
        }
    }

    // 6. Delete dead tracks and collect confirmed active tracks
    std::vector<TrackedObject> active_outputs;
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [&](InternalTrack& t) {
            if (t.meta.time_since_update > max_age_) return true;
            if (t.meta.state == TrackState::Tentative && t.meta.time_since_update > 2) return true;
            if (t.meta.time_since_update > 0 && t.meta.state == TrackState::Confirmed) {
                t.meta.state = TrackState::Lost;
            }
            return false;
        }),
        tracks_.end()
    );

    for (const auto& t : tracks_) {
        if (t.meta.state == TrackState::Confirmed || (t.meta.state == TrackState::Lost && t.meta.time_since_update <= 2)) {
            active_outputs.push_back(t.meta);
        }
    }
    return active_outputs;
}

void STVMeldedTracker::update_matched_track(InternalTrack& trk, const DetectionObservation& det) {
    trk.kf.update(det.xc, det.yc, det.w, det.h);
    trk.kf.current_box(trk.meta.xc, trk.meta.yc, trk.meta.w, trk.meta.h);
    trk.meta.vx = trk.kf.x[4];
    trk.meta.vy = trk.kf.x[5];
    trk.meta.score = det.score;
    trk.meta.hits++;
    trk.meta.time_since_update = 0;
    if (trk.meta.hits >= min_hits_) {
        trk.meta.state = TrackState::Confirmed;
    }
    if (!det.polygon_xy.empty()) {
        trk.meta.polygon_xy = det.polygon_xy;
    }
}

std::vector<TrackedObject> STVMeldedTracker::step_degraded(
    float degradation_factor,
    float dt_scale
) {
    const float factor = std::clamp(degradation_factor, 0.05f, 0.99f);
    for (auto& trk : tracks_) {
        trk.kf.predict(dt_scale, 0.0f, 0.0f);
        trk.kf.current_box(trk.meta.xc, trk.meta.yc, trk.meta.w, trk.meta.h);
        trk.meta.vx = trk.kf.x[4];
        trk.meta.vy = trk.kf.x[5];
        trk.meta.age++;
        trk.meta.time_since_update++;
        trk.meta.score *= factor;
        if (trk.meta.state == TrackState::Confirmed) {
            trk.meta.state = TrackState::Lost;
        }
    }

    // Prune tracks exceeding max_age_
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [&](InternalTrack& t) {
            return t.meta.time_since_update > max_age_ ||
                   (t.meta.state == TrackState::Tentative && t.meta.time_since_update > 2);
        }),
        tracks_.end()
    );

    std::vector<TrackedObject> degraded_outputs;
    for (const auto& t : tracks_) {
        if (t.meta.state == TrackState::Confirmed || (t.meta.state == TrackState::Lost && t.meta.time_since_update <= 3)) {
            degraded_outputs.push_back(t.meta);
        }
    }
    return degraded_outputs;
}

} // namespace stv::tracker
