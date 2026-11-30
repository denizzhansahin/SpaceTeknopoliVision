// core_cpp/include/stv/nn/bifpn_neck.hpp
#pragma once

#include <vector>
#include <cstdint>
#include <algorithm>

namespace stv::nn {

/**
 * @brief Fast Normalized Fusion Kernel for BiFPN nodes.
 * Equation: Out = sum(ReLU(w_i) * F_i) / (sum(ReLU(w_i)) + eps)
 */
inline void fast_normalized_fusion_cpu(
    const std::vector<const float*>& inputs,
    const float* weights,
    float* output,
    int64_t num_inputs,
    int64_t total_elements,
    float eps = 1e-4f
) noexcept {
    float w_sum = eps;
    std::vector<float> positive_w(num_inputs);
    for (int64_t i = 0; i < num_inputs; ++i) {
        positive_w[i] = std::max(0.0f, weights[i]);
        w_sum += positive_w[i];
    }

    float inv_w_sum = 1.0f / w_sum;
    for (int64_t i = 0; i < num_inputs; ++i) {
        positive_w[i] *= inv_w_sum;
    }

    std::fill_n(output, total_elements, 0.0f);
    for (int64_t i = 0; i < num_inputs; ++i) {
        float pw = positive_w[i];
        const float* in_ptr = inputs[i];
        for (int64_t j = 0; j < total_elements; ++j) {
            output[j] += pw * in_ptr[j];
        }
    }
}

} // namespace stv::nn
