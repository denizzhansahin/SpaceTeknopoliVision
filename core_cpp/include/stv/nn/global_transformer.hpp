// core_cpp/include/stv/nn/global_transformer.hpp
#pragma once

#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace stv::nn {

/**
 * @brief C++20 Root Mean Square Layer Normalization (Pre-RMSNorm).
 * RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight
 */
inline void rms_norm_forward_cpu(
    const float* __restrict x,
    const float* __restrict weight,
    float* __restrict out,
    int64_t N,
    int64_t C,
    float eps = 1e-6f
) noexcept {
    for (int64_t n = 0; n < N; ++n) {
        const float* x_n = x + n * C;
        float* out_n = out + n * C;

        float sum_sq = 0.0f;
        for (int64_t c = 0; c < C; ++c) {
            sum_sq += x_n[c] * x_n[c];
        }

        float rsqrt_val = 1.0f / std::sqrt((sum_sq / static_cast<float>(C)) + eps);

        for (int64_t c = 0; c < C; ++c) {
            out_n[c] = x_n[c] * rsqrt_val * weight[c];
        }
    }
}

/**
 * @brief SiLU (Swish-1) activation function: x * sigmoid(x).
 */
inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

/**
 * @brief SwiGLU Feed-Forward Network: (SiLU(x * W1) * (x * W2)) * W3.
 */
inline void swiglu_forward_cpu(
    const float* __restrict gate,  // [N, hidden_dim]
    const float* __restrict value, // [N, hidden_dim]
    float* __restrict out,         // [N, hidden_dim]
    int64_t N,
    int64_t hidden_dim
) noexcept {
    for (int64_t i = 0; i < N * hidden_dim; ++i) {
        out[i] = silu(gate[i]) * value[i];
    }
}

} // namespace stv::nn
