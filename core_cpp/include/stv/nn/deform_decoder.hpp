// core_cpp/include/stv/nn/deform_decoder.hpp
#pragma once

#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "stv/nn/ms_deform_attn.hpp"

namespace stv::nn {

/**
 * @brief Inverse-Sigmoid (Logit / Log-Odds) with numerical clamping.
 */
inline float inverse_sigmoid(float p, float eps = 1e-5f) noexcept {
    p = std::clamp(p, eps, 1.0f - eps);
    return std::log(p / (1.0f - p));
}

/**
 * @brief Sigmoid activation.
 */
inline float sigmoid(float z) noexcept {
    return 1.0f / (1.0f + std::exp(-z));
}

/**
 * @brief Iterative Box Refinement in Logit Space:
 * b_refined = Sigmoid(delta_b + InvSigmoid(b_ref))
 */
inline void refine_box_inverse_sigmoid(
    const float ref_box[4],
    const float delta_box[4],
    float out_box[4]
) noexcept {
    for (int i = 0; i < 4; ++i) {
        float logit_ref = inverse_sigmoid(ref_box[i]);
        out_box[i] = sigmoid(logit_ref + delta_box[i]);
    }
}

} // namespace stv::nn
