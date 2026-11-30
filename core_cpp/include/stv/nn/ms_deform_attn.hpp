// core_cpp/include/stv/nn/ms_deform_attn.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace stv::nn {

/**
 * @brief Multi-Scale Deformable Cross-Attention CPU SIMD Forward Kernel.
 *
 * Implements continuous subpixel bilinear interpolation sampling across K points
 * per head per level as derived in Section 3.6.2.
 */
inline void ms_deform_attn_forward_cpu(
    const float* __restrict value,           // [B, N_enc, M, d_k]
    const int64_t* __restrict spatial_shapes,// [L, 2] -> (H_l, W_l)
    const int64_t* __restrict level_start_idx,// [L]
    const float* __restrict sampling_locs,   // [B, Q, M, L, K, 2] in [0, 1]
    const float* __restrict attn_weights,    // [B, Q, M, L, K]
    float* __restrict output,                // [B, Q, M * d_k]
    int64_t B, int64_t N_enc, int64_t M, int64_t d_k,
    int64_t Q, int64_t L, int64_t K
) noexcept {
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t q = 0; q < Q; ++q) {
            float* out_ptr = output + (b * Q + q) * (M * d_k);

            for (int64_t m = 0; m < M; ++m) {
                float* head_out = out_ptr + m * d_k;
                std::fill_n(head_out, d_k, 0.0f);

                for (int64_t l = 0; l < L; ++l) {
                    const int64_t h_l = spatial_shapes[l * 2 + 0];
                    const int64_t w_l = spatial_shapes[l * 2 + 1];
                    const int64_t level_start = level_start_idx[l];

                    for (int64_t k = 0; k < K; ++k) {
                        const int64_t loc_idx = ((((b * Q + q) * M + m) * L + l) * K + k);
                        const float u_norm = sampling_locs[loc_idx * 2 + 0];
                        const float v_norm = sampling_locs[loc_idx * 2 + 1];
                        const float weight = attn_weights[loc_idx];

                        // Map [0, 1] normalized coord to continuous pixel space
                        const float u = u_norm * static_cast<float>(w_l) - 0.5f;
                        const float v = v_norm * static_cast<float>(h_l) - 0.5f;

                        if (u <= -1.0f || v <= -1.0f || u >= static_cast<float>(w_l) || v >= static_cast<float>(h_l)) {
                            continue;
                        }

                        const int64_t x0 = static_cast<int64_t>(std::floor(u));
                        const int64_t y0 = static_cast<int64_t>(std::floor(v));
                        const int64_t x1 = x0 + 1;
                        const int64_t y1 = y0 + 1;

                        const float alpha = u - static_cast<float>(x0);
                        const float beta  = v - static_cast<float>(y0);

                        const float w00 = (1.0f - alpha) * (1.0f - beta) * weight;
                        const float w01 = alpha * (1.0f - beta) * weight;
                        const float w10 = (1.0f - alpha) * beta * weight;
                        const float w11 = alpha * beta * weight;

                        const float* val_base = value + (b * N_enc + level_start) * (M * d_k) + m * d_k;
                        const int64_t stride_tok = M * d_k;

                        if (y0 >= 0 && x0 >= 0 && y0 < h_l && x0 < w_l) {
                            const float* v00 = val_base + (y0 * w_l + x0) * stride_tok;
                            for (int64_t d = 0; d < d_k; ++d) head_out[d] += w00 * v00[d];
                        }
                        if (y0 >= 0 && x1 >= 0 && y0 < h_l && x1 < w_l) {
                            const float* v01 = val_base + (y0 * w_l + x1) * stride_tok;
                            for (int64_t d = 0; d < d_k; ++d) head_out[d] += w01 * v01[d];
                        }
                        if (y1 >= 0 && x0 >= 0 && y1 < h_l && x0 < w_l) {
                            const float* v10 = val_base + (y1 * w_l + x0) * stride_tok;
                            for (int64_t d = 0; d < d_k; ++d) head_out[d] += w10 * v10[d];
                        }
                        if (y1 >= 0 && x1 >= 0 && y1 < h_l && x1 < w_l) {
                            const float* v11 = val_base + (y1 * w_l + x1) * stride_tok;
                            for (int64_t d = 0; d < d_k; ++d) head_out[d] += w11 * v11[d];
                        }
                    }
                }
            }
        }
    }
}

} // namespace stv::nn
