// core_cpp/src/memory/entity_store.cpp
#include "stv/memory/entity_store.hpp"
#include <limits>
#include <algorithm>

namespace stv::memory {

void MultiViewBank::add_view(ViewDescriptor view) {
    if (view.embedding.empty()) return;

    if (views_.size() < max_views_) {
        views_.push_back(std::move(view));
        return;
    }

    // Capacity reached: Diversity pruning
    // Find pair of views with highest cosine similarity (most redundant)
    float max_sim = -1.0f;
    size_t prune_idx = 0;

    for (size_t i = 0; i < views_.size(); ++i) {
        for (size_t j = i + 1; j < views_.size(); ++j) {
            float sim = views_[i].cosine_similarity(views_[j].embedding);
            if (sim > max_sim) {
                max_sim = sim;
                // Drop the one with lower quality score
                prune_idx = (views_[i].quality_score < views_[j].quality_score) ? i : j;
            }
        }
    }

    // Replace the most redundant view if new view has decent quality
    if (view.quality_score >= views_[prune_idx].quality_score * 0.7f) {
        views_[prune_idx] = std::move(view);
    }
}

float MultiViewBank::max_cosine_similarity(const std::vector<float>& query_embedding) const noexcept {
    if (views_.empty() || query_embedding.empty()) return 0.0f;

    float best_sim = -1.0f;
    for (const auto& v : views_) {
        float sim = v.cosine_similarity(query_embedding);
        if (sim > best_sim) {
            best_sim = sim;
        }
    }
    return std::max(0.0f, best_sim);
}

void EntityRecord::add_alias(std::string_view alias, bool make_canonical) {
    std::string a_str(alias);
    if (!has_alias(alias)) {
        user_aliases.push_back(a_str);
    }
    if (make_canonical) {
        canonical_label = a_str;
    }
}

bool EntityRecord::has_alias(std::string_view alias) const noexcept {
    if (canonical_label == alias) return true;
    for (const auto& a : user_aliases) {
        if (a == alias) return true;
    }
    return false;
}

IdentityHypothesis MultiEvidenceMatcher::match_tracklet(
    const TrackletInput& tracklet,
    const std::vector<EntityRecord>& candidate_entities,
    const std::vector<uint64_t>& active_assigned_entity_ids_in_frame
) const {
    struct ScoredCandidate {
        uint64_t entity_id;
        float score;
    };

    std::vector<ScoredCandidate> scored;
    scored.reserve(candidate_entities.size());

    for (const auto& ent : candidate_entities) {
        // Skip archived / merged tombstones
        if (ent.status == IdentityStatus::Archived || ent.merged_into_entity_id > 0) {
            continue;
        }

        // Gate 1: Co-occurrence check (no-cloning rule)
        // An entity cannot be simultaneously assigned to two distinct tracklets in the same frame
        bool already_in_frame = false;
        for (uint64_t active_id : active_assigned_entity_ids_in_frame) {
            if (active_id == ent.entity_id) {
                already_in_frame = true;
                break;
            }
        }
        if (already_in_frame) {
            continue;
        }

        // Gate 2: Semantic class consistency
        if (!tracklet.class_label.empty() && !ent.canonical_label.empty()) {
            if (tracklet.class_label != "unknown" && ent.canonical_label != "unknown") {
                if (tracklet.class_label != ent.canonical_label) {
                    continue;
                }
            }
        }

        // 1. Appearance similarity
        float s_app = ent.view_bank.max_cosine_similarity(tracklet.embedding);

        // 2. Spatial / Kinematic continuity
        float s_spatial = 1.0f;
        if (tracklet.position_m.has_value() && ent.has_position) {
            double dist = tracklet.position_m->distance_to(ent.last_known_position);
            double dt_s = 1.0;
            if (tracklet.timestamp_ns > ent.last_seen_ns && ent.last_seen_ns > 0) {
                dt_s = static_cast<double>(tracklet.timestamp_ns - ent.last_seen_ns) * 1e-9;
            }
            double allowed_dist = static_cast<double>(config_.max_spatial_distance_m) +
                                  dt_s * static_cast<double>(config_.max_velocity_m_s);
            if (dist > allowed_dist) {
                // Beyond reach - gate out
                continue;
            }
            s_spatial = static_cast<float>(std::max(0.0, 1.0 - (dist / allowed_dist)));
        }

        float combined = config_.appearance_weight * s_app + config_.spatial_weight * s_spatial;
        scored.push_back({ent.entity_id, combined});
    }

    if (scored.empty()) {
        IdentityHypothesis hyp;
        hyp.candidate_entity_id = 0;
        hyp.score = 0.0f;
        hyp.runner_up_margin = 0.0f;
        hyp.decision = IdentityDecisionState::NewProvisional;
        hyp.gate_reason = "No eligible candidate within gates";
        return hyp;
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredCandidate& a, const ScoredCandidate& b) {
        return a.score > b.score;
    });

    const auto& best = scored[0];
    if (best.score < config_.match_threshold) {
        IdentityHypothesis hyp;
        hyp.candidate_entity_id = best.entity_id;
        hyp.score = best.score;
        hyp.runner_up_margin = 0.0f;
        hyp.decision = IdentityDecisionState::NewProvisional;
        hyp.gate_reason = "Best score below match threshold";
        return hyp;
    }

    // Check runner-up margin for ambiguity
    float runner_up_margin = std::numeric_limits<float>::infinity();
    std::vector<uint64_t> competing;
    competing.push_back(best.entity_id);

    if (scored.size() > 1) {
        runner_up_margin = best.score - scored[1].score;
        if (runner_up_margin < config_.ambiguity_margin) {
            // Ambiguity detected: SPAT-T009
            for (size_t i = 1; i < scored.size(); ++i) {
                if (best.score - scored[i].score < config_.ambiguity_margin) {
                    competing.push_back(scored[i].entity_id);
                }
            }
            IdentityHypothesis hyp;
            hyp.candidate_entity_id = best.entity_id;
            hyp.score = best.score;
            hyp.runner_up_margin = runner_up_margin;
            hyp.decision = IdentityDecisionState::AmbiguousHold;
            hyp.gate_reason = "Ambiguous: runner-up margin below threshold (SPAT-T009)";
            hyp.competing_candidate_ids = std::move(competing);
            return hyp;
        }
    }

    // Confirmed single dominant match
    IdentityHypothesis hyp;
    hyp.candidate_entity_id = best.entity_id;
    hyp.score = best.score;
    hyp.runner_up_margin = runner_up_margin;
    hyp.decision = IdentityDecisionState::Matched;
    hyp.gate_reason = "Confident single candidate match";
    return hyp;
}

} // namespace stv::memory
