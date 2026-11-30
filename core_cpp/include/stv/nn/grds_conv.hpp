// core_cpp/include/stv/nn/grds_conv.hpp
#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>

namespace stv::nn {

/**
 * @brief Dynamic Efficient Channel Attention (ECA) 1D Kernel Size Calculator.
 * Equation: k = |(log2(C) + 1) / 2|_odd
 */
inline int64_t compute_eca_kernel_size(int64_t channels) noexcept {
    int64_t k = static_cast<int64_t>((std::log2(std::max<int64_t>(1, channels)) + 1.0) / 2.0);
    if (k % 2 == 0) k += 1;
    return std::max<int64_t>(3, k);
}

/**
 * @brief GRDS Block Depthwise Reparameterization Fusion.
 * Fuses 7x7, 5x5, 3x3 depthwise convs and identity Dirac delta into a single 7x7 depthwise kernel.
 */
inline void fuse_depthwise_7x7(
    int64_t channels,
    const float* w7, const float* b7,
    const float* w5, const float* b5,
    const float* w3, const float* b3,
    const float* wid, const float* bid,
    float* out_w7_fused,
    float* out_b7_fused
) noexcept {
    std::fill_n(out_w7_fused, channels * 49, 0.0f);

    for (int64_t c = 0; c < channels; ++c) {
        out_b7_fused[c] = b7[c] + b5[c] + b3[c] + bid[c];

        int64_t base7 = c * 49;
        int64_t base5 = c * 25;
        int64_t base3 = c * 9;

        // 1. Copy 7x7 weights directly
        for (int i = 0; i < 49; ++i) {
            out_w7_fused[base7 + i] += w7[base7 + i];
        }

        // 2. Embed 5x5 into center of 7x7 (padding 1 on all sides: row 1..5, col 1..5)
        for (int r = 0; r < 5; ++r) {
            for (int col = 0; col < 5; ++col) {
                out_w7_fused[base7 + (r + 1) * 7 + (col + 1)] += w5[base5 + r * 5 + col];
            }
        }

        // 3. Embed 3x3 into center of 7x7 (padding 2 on all sides: row 2..4, col 2..4)
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                out_w7_fused[base7 + (r + 2) * 7 + (col + 2)] += w3[base3 + r * 3 + col];
            }
        }

        // 4. Embed Dirac identity into center of 7x7 (row 3, col 3: index 24)
        out_w7_fused[base7 + 24] += wid[c];
    }
}

} // namespace stv::nn
