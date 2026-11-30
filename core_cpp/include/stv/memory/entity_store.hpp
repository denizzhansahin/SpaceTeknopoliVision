// core_cpp/include/stv/memory/entity_store.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <optional>
#include <algorithm>
#include <string_view>
#include "stv/vision/contracts/spatial_contracts.hpp"

namespace stv::memory {

enum class IdentityStatus : uint8_t {
    Provisional = 0,
    Confirmed   = 1,
    Ambiguous   = 2,
    Archived    = 3
};

inline std::ostream& operator<<(std::ostream& os, IdentityStatus s) {
    switch (s) {
        case IdentityStatus::Provisional: return os << "Provisional";
        case IdentityStatus::Confirmed:   return os << "Confirmed";
        case IdentityStatus::Ambiguous:   return os << "Ambiguous";
        case IdentityStatus::Archived:    return os << "Archived";
        default:                          return os << "Unknown";
    }
}

enum class IdentityDecisionState : uint8_t {
    Matched        = 0,
    AmbiguousHold  = 1,
    NewProvisional = 2,
    RejectedGate   = 3
};

inline std::ostream& operator<<(std::ostream& os, IdentityDecisionState d) {
    switch (d) {
        case IdentityDecisionState::Matched:        return os << "Matched";
        case IdentityDecisionState::AmbiguousHold:  return os << "AmbiguousHold";
        case IdentityDecisionState::NewProvisional: return os << "NewProvisional";
        case IdentityDecisionState::RejectedGate:   return os << "RejectedGate";
        default:                                    return os << "Unknown";
    }
}

struct ViewDescriptor {
    uint64_t view_id{0};
    uint64_t entity_id{0};
    uint64_t capture_timestamp_ns{0};
    std::vector<float> embedding; // L2-normalized float32
    float quality_score{1.0f};
    float viewing_angle_rad{0.0f};

    [[nodiscard]] float cosine_similarity(const std::vector<float>& other) const noexcept {
        if (embedding.empty() || other.size() != embedding.size()) return 0.0f;
        float dot = 0.0f;
        float norm_a = 0.0f;
        float norm_b = 0.0f;
        for (size_t i = 0; i < embedding.size(); ++i) {
            dot += embedding[i] * other[i];
            norm_a += embedding[i] * embedding[i];
            norm_b += other[i] * other[i];
        }
        float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        if (denom < 1e-6f) return 0.0f;
        return std::clamp(dot / denom, -1.0f, 1.0f);
    }
};

class MultiViewBank {
public:
    explicit MultiViewBank(size_t max_views = 16) : max_views_(max_views) {}

    [[nodiscard]] size_t size() const noexcept { return views_.size(); }
    [[nodiscard]] bool empty() const noexcept { return views_.empty(); }
    [[nodiscard]] const std::vector<ViewDescriptor>& views() const noexcept { return views_; }

    void add_view(ViewDescriptor view);
    [[nodiscard]] float max_cosine_similarity(const std::vector<float>& query_embedding) const noexcept;
    void clear() noexcept { views_.clear(); }

private:
    size_t max_views_{16};
    std::vector<ViewDescriptor> views_;
};

struct EntityRecord {
    uint64_t entity_id{0};
    std::string canonical_label{"unknown"};
    std::vector<std::string> user_aliases;
    IdentityStatus status{IdentityStatus::Provisional};
    uint64_t created_at_ns{0};
    uint64_t first_seen_ns{0};
    uint64_t last_seen_ns{0};
    stv::vision::Point3D<double> last_known_position{0.0, 0.0, 0.0};
    bool has_position{false};
    uint64_t active_track_id{0};
    uint64_t merged_into_entity_id{0}; // 0 = not merged, >0 = redirected to canonical target
    MultiViewBank view_bank;

    void add_alias(std::string_view alias, bool make_canonical = false);
    [[nodiscard]] bool has_alias(std::string_view alias) const noexcept;
};

struct MatcherConfig {
    float appearance_weight{0.75f};
    float spatial_weight{0.25f};
    float match_threshold{0.50f};
    float ambiguity_margin{0.10f};
    float max_spatial_distance_m{5.0f};
    float max_velocity_m_s{3.0f};
};

struct TrackletInput {
    uint64_t track_id{0};
    int32_t class_id{0};
    std::string class_label;
    std::vector<float> embedding;
    std::optional<stv::vision::Point3D<double>> position_m;
    uint64_t timestamp_ns{0};
    float quality_score{1.0f};
};

struct IdentityHypothesis {
    uint64_t candidate_entity_id{0};
    float score{0.0f};
    float runner_up_margin{0.0f};
    IdentityDecisionState decision{IdentityDecisionState::NewProvisional};
    std::string gate_reason;
    std::vector<uint64_t> competing_candidate_ids;
};

class MultiEvidenceMatcher {
public:
    explicit MultiEvidenceMatcher(MatcherConfig config = MatcherConfig{}) : config_(config) {}

    [[nodiscard]] IdentityHypothesis match_tracklet(
        const TrackletInput& tracklet,
        const std::vector<EntityRecord>& candidate_entities,
        const std::vector<uint64_t>& active_assigned_entity_ids_in_frame
    ) const;

    [[nodiscard]] const MatcherConfig& config() const noexcept { return config_; }

private:
    MatcherConfig config_;
};

} // namespace stv::memory
