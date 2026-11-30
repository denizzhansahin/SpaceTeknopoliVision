#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>

namespace stv::vision::tasks {

/**
 * @brief Promptable mask candidate with individual quality terms.
 * Conforms to Plan 18 Section 4.2 multi-candidate selection.
 */
struct PromptableMaskCandidate {
    const uint8_t* mask_data{nullptr};  // Binary or probabilistic mask (H x W)
    size_t height{0};
    size_t width{0};
    float model_score{0.0f};           // q_model: Model internal confidence
    float boundary_score{0.0f};        // q_boundary: Alignment with image edges
    float temporal_penalty{0.0f};      // q_temporal: Discrepancy with optical flow / warped history
    float conflict_penalty{0.0f};      // q_conflict: Violation of positive/negative prompt constraints

    /**
     * @brief Evaluates composite auxiliary ranking score q_k:
     * q_k = alpha * q_model + beta * q_boundary - gamma * q_temporal - delta * q_conflict
     */
    [[nodiscard]] float compute_composite_score(float alpha = 1.0f,
                                               float beta = 0.5f,
                                               float gamma = 0.3f,
                                               float delta = 1.0f) const noexcept {
        return (alpha * model_score) +
               (beta * boundary_score) -
               (gamma * temporal_penalty) -
               (delta * conflict_penalty);
    }
};

/**
 * @brief Selects the best candidate mask index according to the composite score formula.
 */
inline size_t select_best_mask_candidate(const std::vector<PromptableMaskCandidate>& candidates,
                                         float alpha = 1.0f,
                                         float beta = 0.5f,
                                         float gamma = 0.3f,
                                         float delta = 1.0f) {
    if (candidates.empty()) return 0;

    size_t best_idx = 0;
    float best_score = candidates[0].compute_composite_score(alpha, beta, gamma, delta);

    for (size_t i = 1; i < candidates.size(); ++i) {
        float score = candidates[i].compute_composite_score(alpha, beta, gamma, delta);
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    return best_idx;
}

} // namespace stv::vision::tasks
