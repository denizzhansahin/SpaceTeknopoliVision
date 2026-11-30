// core_cpp/include/stv/nn/dual_heads.hpp
#pragma once

#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "stv/nn/deform_decoder.hpp"
#include "stv/nn/global_transformer.hpp"

namespace stv::nn {

/**
 * @brief Dynamic Convolution Evaluation for a Single Object Query.
 *
 * Runs 2-layer dynamic convolution on F_mask [C_proto, H, W] using instance parameters:
 * W1: [C_dyn, C_proto]
 * b1: [C_dyn]
 * W2: [1, C_dyn]
 * b2: [1]
 * Output: Mask Logits [H, W]
 */
inline void dynamic_mask_conv_cpu(
    const float* __restrict f_mask, // [C_proto, H * W]
    const float* __restrict w1,     // [C_dyn, C_proto]
    const float* __restrict b1,     // [C_dyn]
    const float* __restrict w2,     // [1, C_dyn]
    float b2,
    float* __restrict out_mask,     // [H * W]
    int64_t c_proto,
    int64_t c_dyn,
    int64_t num_pixels
) noexcept {
    std::vector<float> h(c_dyn);

    for (int64_t p = 0; p < num_pixels; ++p) {
        // Layer 1: h = SiLU(w1 * f_mask[:, p] + b1)
        for (int64_t d = 0; d < c_dyn; ++d) {
            float sum = b1[d];
            const float* w1_row = w1 + d * c_proto;
            for (int64_t c = 0; c < c_proto; ++c) {
                sum += w1_row[c] * f_mask[c * num_pixels + p];
            }
            h[d] = silu(sum);
        }

        // Layer 2: out = w2 * h + b2
        float out_val = b2;
        for (int64_t d = 0; d < c_dyn; ++d) {
            out_val += w2[d] * h[d];
        }

        out_mask[p] = out_val;
    }
}

} // namespace stv::nn
