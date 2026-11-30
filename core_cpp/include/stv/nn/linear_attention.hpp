// core_cpp/include/stv/nn/linear_attention.hpp
#pragma once

#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace stv::nn {

/**
 * @brief Focused Linear Attention Kernel Mapping: phi(x) = (ELU(x) + 1)^focus_power
 */
inline float focused_kernel(float x, float power = 2.0f) noexcept {
    float elu_val = (x > 0.0f) ? x : (std::exp(x) - 1.0f);
    return std::pow(elu_val + 1.0f, power);
}

/**
 * @brief O(N) Focused Linear Attention CPU Compute Function.
 *
 * Matrix dimensions:
 * Q: [N, d_k]
 * K: [N, d_k]
 * V: [N, d_v]
 * Output: [N, d_v]
 *
 * Intermediate memory:
 * KV: [d_k, d_v] (Constant size, independent of spatial resolution N!)
 */
inline void focused_linear_attention_cpu(
    const float* __restrict q, // [N, d_k]
    const float* __restrict k, // [N, d_k]
    const float* __restrict v, // [N, d_v]
    float* __restrict out,     // [N, d_v]
    int64_t N, int64_t d_k, int64_t d_v,
    float focus_power = 2.0f
) noexcept {
    // 1. Compute KV = phi(K)^T * V in O(N * d_k * d_v) time
    std::vector<float> kv(d_k * d_v, 0.0f);
    std::vector<float> z(d_k, 0.0f); // Sum of phi(K) along N

    for (int64_t n = 0; n < N; ++n) {
        const float* k_n = k + n * d_k;
        const float* v_n = v + n * d_v;

        for (int64_t i = 0; i < d_k; ++i) {
            float phi_k = focused_kernel(k_n[i], focus_power);
            z[i] += phi_k;

            for (int64_t j = 0; j < d_v; ++j) {
                kv[i * d_v + j] += phi_k * v_n[j];
            }
        }
    }

    // 2. Compute Out = phi(Q) * KV / (phi(Q) * z) in O(N * d_k * d_v) time
    for (int64_t n = 0; n < N; ++n) {
        const float* q_n = q + n * d_k;
        float* out_n = out + n * d_v;

        float normalizer = 1e-6f;
        std::fill_n(out_n, d_v, 0.0f);

        for (int64_t i = 0; i < d_k; ++i) {
            float phi_q = focused_kernel(q_n[i], focus_power);
            normalizer += phi_q * z[i];

            for (int64_t j = 0; j < d_v; ++j) {
                out_n[j] += phi_q * kv[i * d_v + j];
            }
        }

        float inv_norm = 1.0f / normalizer;
        for (int64_t j = 0; j < d_v; ++j) {
            out_n[j] *= inv_norm;
        }
    }
}

} // namespace stv::nn
