// core_cpp/include/stv/nn/aniso_stem.hpp
#pragma once

#include <vector>
#include <cmath>
#include <memory>
#include <cstring>
#include <algorithm>
#include "stv/core/tensor.hpp"

namespace stv::nn {

/**
 * @brief C++20 Anisotropic Convolutional Layer with Structural Reparameterization.
 * 
 * Supports training multibranch representation (3x3, 1x3, 3x1, 1x1)
 * and fused inference 3x3 kernel calculation.
 */
class STVAnisoConv {
public:
    int64_t in_channels;
    int64_t out_channels;
    int64_t stride;
    bool is_fused = false;

    // Fused weights: [out_channels, in_channels, 3, 3]
    std::vector<float> fused_weights;
    // Fused biases: [out_channels]
    std::vector<float> fused_biases;

    STVAnisoConv(int64_t in_c, int64_t out_c, int64_t s = 1)
        : in_channels(in_c), out_channels(out_c), stride(s) {
        fused_weights.resize(out_channels * in_channels * 9, 0.0f);
        fused_biases.resize(out_channels, 0.0f);
    }

    /**
     * @brief Analytically merges 4 branches into a single 3x3 Conv + Bias.
     * Implements Section 3.2.2 formulas:
     * W_fused = W_hat(3x3) + Pad(W_hat(1x3)) + Pad(W_hat(3x1)) + Pad(W_hat(1x1))
     * b_fused = b_hat(3x3) + b_hat(1x3) + b_hat(3x1) + b_hat(1x1)
     */
    void fuse_branches(
        const float* w3x3, const float* b3x3,
        const float* w1x3, const float* b1x3,
        const float* w3x1, const float* b3x1,
        const float* w1x1, const float* b1x1
    ) {
        std::fill(fused_weights.begin(), fused_weights.end(), 0.0f);
        std::fill(fused_biases.begin(), fused_biases.end(), 0.0f);

        for (int64_t oc = 0; oc < out_channels; ++oc) {
            fused_biases[oc] = b3x3[oc] + b1x3[oc] + b3x1[oc] + b1x1[oc];

            for (int64_t ic = 0; ic < in_channels; ++ic) {
                int64_t base_idx_3x3 = (oc * in_channels + ic) * 9;
                int64_t base_idx_1x3 = (oc * in_channels + ic) * 3;
                int64_t base_idx_3x1 = (oc * in_channels + ic) * 3;
                int64_t base_idx_1x1 = (oc * in_channels + ic) * 1;

                // 1. Copy 3x3 weights directly
                for (int k = 0; k < 9; ++k) {
                    fused_weights[base_idx_3x3 + k] += w3x3[base_idx_3x3 + k];
                }

                // 2. Embed 1x3 into middle row of 3x3 (row 1: indices 3, 4, 5)
                fused_weights[base_idx_3x3 + 3] += w1x3[base_idx_1x3 + 0];
                fused_weights[base_idx_3x3 + 4] += w1x3[base_idx_1x3 + 1];
                fused_weights[base_idx_3x3 + 5] += w1x3[base_idx_1x3 + 2];

                // 3. Embed 3x1 into middle column of 3x3 (col 1: indices 1, 4, 7)
                fused_weights[base_idx_3x3 + 1] += w3x1[base_idx_3x1 + 0];
                fused_weights[base_idx_3x3 + 4] += w3x1[base_idx_3x1 + 1];
                fused_weights[base_idx_3x3 + 7] += w3x1[base_idx_3x1 + 2];

                // 4. Embed 1x1 into center of 3x3 (row 1, col 1: index 4)
                fused_weights[base_idx_3x3 + 4] += w1x1[base_idx_1x1 + 0];
            }
        }
        is_fused = true;
    }
};

class STVAnisoStem {
public:
    STVAnisoConv block1;
    STVAnisoConv block2;

    STVAnisoStem(int64_t in_c = 3, int64_t c1 = 16, int64_t c2 = 32)
        : block1(in_c, c1, 2), block2(c1, c2, 2) {}
};

} // namespace stv::nn
