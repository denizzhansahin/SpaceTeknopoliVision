// core_cpp/include/stv/memory/temporal_state_cache.hpp
#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "stv/memory/temporal_memory_contracts.hpp"

namespace stv::memory {

/**
 * @brief Configuration parameters for Temporal State Cache (Planlama-21 Section 3.3, 5.2 & 7.3).
 */
struct StateCacheConfig {
    std::size_t max_tracks{512};
    std::int64_t max_track_age_ms{1500};
    std::uint32_t max_missed_frames{30};
    std::uint32_t min_hits_to_confirm{2};
    double iou_match_threshold{0.30};
    double association_ambiguity_margin{0.08};
    double ema_alpha{0.30};
};

/**
 * @brief Concrete C++20 implementation of ITemporalStateCache.
 * Provides discrete state prediction, IoU matching, track lifecycle, and ambiguity detection.
 */
class TemporalStateCache : public ITemporalStateCache {
public:
    TemporalStateCache()
        : config_() {}

    explicit TemporalStateCache(StateCacheConfig config)
        : config_(config) {}

    ~TemporalStateCache() override = default;

    void begin_frame(const FrameContext& frame) override {
        std::lock_guard<std::mutex> lock(mutex_);
        current_frame_ = frame;
    }

    std::vector<TrackState> predict(std::int64_t timestamp_ns) override {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<TrackState> predicted;
        predicted.reserve(tracks_.size());

        for (auto& [id, trk] : tracks_) {
            if (trk.status == TrackStatus::Removed) continue;

            if (timestamp_ns > trk.last_timestamp_ns && trk.last_timestamp_ns > 0) {
                const double dt = static_cast<double>(timestamp_ns - trk.last_timestamp_ns) * 1e-9;
                if (dt > 0.0 && dt < 2.0) { // Safety ceiling: max 2 seconds extrapolation
                    trk.box.x += trk.vx * dt;
                    trk.box.y += trk.vy * dt;
                }
            }
            predicted.push_back(trk);
        }
        return predicted;
    }

    void update(const FrameContext& frame,
                const std::vector<Box2D>& detections) override {
        std::lock_guard<std::mutex> lock(mutex_);
        current_frame_ = frame;
        const auto now_ns = frame.timestamp_ns > 0 ? frame.timestamp_ns : 
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();

        // 1. Identify active candidate tracks
        std::vector<std::string> active_ids;
        for (const auto& [id, trk] : tracks_) {
            if (trk.status != TrackStatus::Removed) {
                active_ids.push_back(id);
            }
        }

        const std::size_t num_tracks = active_ids.size();
        const std::size_t num_dets = detections.size();

        std::vector<bool> track_matched(num_tracks, false);
        std::vector<bool> det_matched(num_dets, false);

        // 2. Compute cost matrix: C_ij = 1.0 - IoU(track_i, det_j)
        std::vector<std::vector<double>> cost_matrix(num_tracks, std::vector<double>(num_dets, 1.0));
        for (std::size_t i = 0; i < num_tracks; ++i) {
            const auto& trk = tracks_[active_ids[i]];
            for (std::size_t j = 0; j < num_dets; ++j) {
                const double iou = trk.box.iou(detections[j]);
                cost_matrix[i][j] = 1.0 - iou;
            }
        }

        // 3. Greedy bipartite matching
        struct MatchCandidate {
            std::size_t track_idx;
            std::size_t det_idx;
            double cost;
        };
        std::vector<MatchCandidate> candidates;
        candidates.reserve(num_tracks * num_dets);

        const double max_cost = 1.0 - config_.iou_match_threshold;
        for (std::size_t i = 0; i < num_tracks; ++i) {
            for (std::size_t j = 0; j < num_dets; ++j) {
                if (cost_matrix[i][j] <= max_cost) {
                    candidates.push_back({i, j, cost_matrix[i][j]});
                }
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const MatchCandidate& a, const MatchCandidate& b) {
                      return a.cost < b.cost;
                  });

        // 4. Perform assignment with ambiguity margin verification
        for (const auto& match : candidates) {
            if (track_matched[match.track_idx] || det_matched[match.det_idx]) {
                continue;
            }

            // Check ambiguity margin: is there a second best candidate for this detection?
            for (std::size_t other_i = 0; other_i < num_tracks; ++other_i) {
                if (other_i == match.track_idx || track_matched[other_i]) continue;
                const double other_cost = cost_matrix[other_i][match.det_idx];
                if (other_cost <= max_cost && (other_cost - match.cost) < config_.association_ambiguity_margin) {
                    total_ambiguous_matches_++;
                    break;
                }
            }

            track_matched[match.track_idx] = true;
            det_matched[match.det_idx] = true;

            auto& trk = tracks_[active_ids[match.track_idx]];
            const auto& det = detections[match.det_idx];

            // Velocity update
            if (trk.last_timestamp_ns > 0 && now_ns > trk.last_timestamp_ns) {
                const double dt = static_cast<double>(now_ns - trk.last_timestamp_ns) * 1e-9;
                if (dt > 1e-4) {
                    const double raw_vx = (det.x - trk.box.x) / dt;
                    const double raw_vy = (det.y - trk.box.y) / dt;
                    trk.vx = config_.ema_alpha * raw_vx + (1.0 - config_.ema_alpha) * trk.vx;
                    trk.vy = config_.ema_alpha * raw_vy + (1.0 - config_.ema_alpha) * trk.vy;
                }
            }

            trk.box = det;
            trk.last_timestamp_ns = now_ns;
            trk.missed_frames = 0;
            hits_[trk.track_id]++;

            // Lifecycle upgrade
            if (trk.status == TrackStatus::Tentative && hits_[trk.track_id] >= config_.min_hits_to_confirm) {
                trk.status = TrackStatus::Confirmed;
            } else if (trk.status == TrackStatus::Lost) {
                trk.status = TrackStatus::Confirmed;
            }

            // Confidence update
            trk.state_confidence = config_.ema_alpha * 1.0 + (1.0 - config_.ema_alpha) * trk.state_confidence;
        }

        // 5. Unmatched detections -> spawn Tentative tracks
        for (std::size_t j = 0; j < num_dets; ++j) {
            if (!det_matched[j]) {
                if (tracks_.size() < config_.max_tracks) {
                    const std::string new_id = "trk_" + std::to_string(++next_track_num_);
                    TrackState new_trk;
                    new_trk.track_id = new_id;
                    new_trk.status = TrackStatus::Tentative;
                    new_trk.box = detections[j];
                    new_trk.vx = 0.0;
                    new_trk.vy = 0.0;
                    new_trk.last_timestamp_ns = now_ns;
                    new_trk.missed_frames = 0;
                    new_trk.state_confidence = 0.5;

                    tracks_[new_id] = new_trk;
                    hits_[new_id] = 1;
                }
            }
        }

        // 6. Unmatched active tracks -> age and transition to Lost / Removed
        for (std::size_t i = 0; i < num_tracks; ++i) {
            if (!track_matched[i]) {
                auto& trk = tracks_[active_ids[i]];
                trk.missed_frames++;
                const double age_ms = (now_ns - trk.last_timestamp_ns) / 1'000'000.0;

                if (trk.missed_frames > config_.max_missed_frames || age_ms > static_cast<double>(config_.max_track_age_ms)) {
                    trk.status = TrackStatus::Removed;
                } else if (trk.status == TrackStatus::Confirmed) {
                    trk.status = TrackStatus::Lost;
                }
            }
        }

        // 7. Cleanup Removed tracks
        auto it = tracks_.begin();
        while (it != tracks_.end()) {
            if (it->second.status == TrackStatus::Removed) {
                hits_.erase(it->first);
                it = tracks_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void reset_stream(const std::string& stream_id,
                      const std::string& reason) override {
        std::lock_guard<std::mutex> lock(mutex_);
        tracks_.clear();
        hits_.clear();
    }

    [[nodiscard]] std::size_t active_track_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t count = 0;
        for (const auto& [id, trk] : tracks_) {
            if (trk.status == TrackStatus::Confirmed || trk.status == TrackStatus::Tentative) {
                count++;
            }
        }
        return count;
    }

    [[nodiscard]] std::size_t lost_track_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t count = 0;
        for (const auto& [id, trk] : tracks_) {
            if (trk.status == TrackStatus::Lost) {
                count++;
            }
        }
        return count;
    }

    [[nodiscard]] std::uint64_t ambiguous_match_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_ambiguous_matches_;
    }

    [[nodiscard]] std::vector<TrackState> get_all_tracks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<TrackState> result;
        result.reserve(tracks_.size());
        for (const auto& [id, trk] : tracks_) {
            result.push_back(trk);
        }
        return result;
    }

private:
    StateCacheConfig config_;
    mutable std::mutex mutex_;
    FrameContext current_frame_{};
    std::unordered_map<std::string, TrackState> tracks_;
    std::unordered_map<std::string, std::uint32_t> hits_;
    std::uint64_t next_track_num_{0};
    std::uint64_t total_ambiguous_matches_{0};
};

} // namespace stv::memory
