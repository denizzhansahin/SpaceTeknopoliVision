#pragma once

#include <cstddef>
#include <cmath>
#include <algorithm>
#include "embedding_contract.hpp"

namespace stv::nn::vision_language {

/**
 * @brief Scaled contrastive score contract: s_ij = (z_i^T * t_j) / tau.
 */
inline float compute_scaled_score(const float* img_vec, const float* txt_vec,
                                  size_t dim, float temperature = 0.07f,
                                  bool pre_normalized = true) noexcept {
    float cos_sim = cosine_similarity(img_vec, txt_vec, dim, pre_normalized, pre_normalized);
    float tau = std::max(temperature, 1e-6f);
    return cos_sim / tau;
}

/**
 * @brief Evaluates whether an open-vocabulary prediction meets confidence threshold
 * to reject unknown-class false positives.
 */
inline bool is_known_class(float calibrated_score, float threshold = 0.35f) noexcept {
    return calibrated_score >= threshold;
}

} // namespace stv::nn::vision_language
