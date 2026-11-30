// core_cpp/src/nn/winograd_conv3x3.cpp
#include "stv/nn/winograd_conv3x3.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace stv::nn::winograd {

void WinogradConv3x3Engine::transform_kernel_3x3_to_4x4(
    const float* __restrict g,
    float* __restrict U
) noexcept {
    // G = [ 1,    0,    0   ]
    //     [ 0.5,  0.5,  0.5 ]
    //     [ 0.5, -0.5,  0.5 ]
    //     [ 0,    0,    1   ]
    // Step 1: Intermediate G * g (4x3)
    float Gg[4][3];
    for (int j = 0; j < 3; ++j) {
        const float g0 = g[0 * 3 + j];
        const float g1 = g[1 * 3 + j];
        const float g2 = g[2 * 3 + j];

        Gg[0][j] = g0;
        Gg[1][j] = 0.5f * (g0 + g1 + g2);
        Gg[2][j] = 0.5f * (g0 - g1 + g2);
        Gg[3][j] = g2;
    }

    // Step 2: (G * g) * G^T (4x4)
    for (int i = 0; i < 4; ++i) {
        const float m0 = Gg[i][0];
        const float m1 = Gg[i][1];
        const float m2 = Gg[i][2];

        U[i * 4 + 0] = m0;
        U[i * 4 + 1] = 0.5f * (m0 + m1 + m2);
        U[i * 4 + 2] = 0.5f * (m0 - m1 + m2);
        U[i * 4 + 3] = m2;
    }
}

std::vector<float> WinogradConv3x3Engine::precompute_weights_winograd(
    const float* __restrict weights_3x3,
    int32_t out_channels,
    int32_t in_channels
) {
    if (out_channels <= 0 || in_channels <= 0 || weights_3x3 == nullptr) {
        return {};
    }
    std::vector<float> U_all(static_cast<size_t>(out_channels) * in_channels * 16, 0.0f);
    for (int32_t k = 0; k < out_channels; ++k) {
        for (int32_t c = 0; c < in_channels; ++c) {
            const float* g_ptr = weights_3x3 + (static_cast<size_t>(k) * in_channels + c) * 9;
            float* u_ptr = U_all.data() + (static_cast<size_t>(k) * in_channels + c) * 16;
            transform_kernel_3x3_to_4x4(g_ptr, u_ptr);
        }
    }
    return U_all;
}

void WinogradConv3x3Engine::transform_input_tile_4x4(
    const float d[16],
    float V[16]
) noexcept {
    // B^T = [ 1,  0, -1,  0 ]
    //       [ 0,  1,  1,  0 ]
    //       [ 0, -1,  1,  0 ]
    //       [ 0,  1,  0, -1 ]
    // Step 1: B^T * d (4x4)
    float BTd[4][4];
    for (int j = 0; j < 4; ++j) {
        const float d0 = d[0 * 4 + j];
        const float d1 = d[1 * 4 + j];
        const float d2 = d[2 * 4 + j];
        const float d3 = d[3 * 4 + j];

        BTd[0][j] = d0 - d2;
        BTd[1][j] = d1 + d2;
        BTd[2][j] = d2 - d1;
        BTd[3][j] = d1 - d3;
    }

    // Step 2: (B^T * d) * B (4x4)
    for (int i = 0; i < 4; ++i) {
        const float w0 = BTd[i][0];
        const float w1 = BTd[i][1];
        const float w2 = BTd[i][2];
        const float w3 = BTd[i][3];

        V[i * 4 + 0] = w0 - w2;
        V[i * 4 + 1] = w1 + w2;
        V[i * 4 + 2] = w2 - w1;
        V[i * 4 + 3] = w1 - w3;
    }
}

void WinogradConv3x3Engine::transform_output_tile_2x2(
    const float M[16],
    float Y[4],
    float bias_val
) noexcept {
    // A^T = [ 1,  1,  1,  0 ]
    //       [ 0,  1, -1, -1 ]
    // Step 1: A^T * M (2x4)
    float ATM[2][4];
    for (int j = 0; j < 4; ++j) {
        const float m0 = M[0 * 4 + j];
        const float m1 = M[1 * 4 + j];
        const float m2 = M[2 * 4 + j];
        const float m3 = M[3 * 4 + j];

        ATM[0][j] = m0 + m1 + m2;
        ATM[1][j] = m1 - m2 - m3;
    }

    // Step 2: (A^T * M) * A (2x2) + bias
    for (int i = 0; i < 2; ++i) {
        const float a0 = ATM[i][0];
        const float a1 = ATM[i][1];
        const float a2 = ATM[i][2];
        const float a3 = ATM[i][3];

        Y[i * 2 + 0] = (a0 + a1 + a2) + bias_val;
        Y[i * 2 + 1] = (a1 - a2 - a3) + bias_val;
    }
}

void WinogradConv3x3Engine::forward_winograd_f2x2_3x3(
    const float* __restrict input,
    const float* __restrict U_weights,
    const float* __restrict bias,
    float* __restrict output,
    int32_t C_in,
    int32_t C_out,
    int32_t H,
    int32_t W
) noexcept {
    if (input == nullptr || U_weights == nullptr || output == nullptr) return;
    if (C_in <= 0 || C_out <= 0 || H <= 0 || W <= 0) return;

    const int32_t tiles_y = (H + 1) / 2;
    const int32_t tiles_x = (W + 1) / 2;
    const int32_t num_tiles = tiles_y * tiles_x;

    for (int32_t t_idx = 0; t_idx < num_tiles; ++t_idx) {
        const int32_t ty = t_idx / tiles_x;
        const int32_t tx = t_idx % tiles_x;
        const int32_t y_base = ty * 2 - 1; // Stride=2 tiles with padding=1
        const int32_t x_base = tx * 2 - 1;

        // Transform input tiles V_c for all C_in channels
        std::vector<float> V_tile(static_cast<size_t>(C_in) * 16);
        for (int32_t c = 0; c < C_in; ++c) {
            const float* in_c = input + static_cast<size_t>(c) * H * W;
            alignas(64) float d_patch[16];

            for (int32_t py = 0; py < 4; ++py) {
                const int32_t sy = y_base + py;
                for (int32_t px = 0; px < 4; ++px) {
                    const int32_t sx = x_base + px;
                    if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                        d_patch[py * 4 + px] = in_c[sy * W + sx];
                    } else {
                        d_patch[py * 4 + px] = 0.0f;
                    }
                }
            }
            transform_input_tile_4x4(d_patch, V_tile.data() + c * 16);
        }

        // Compute accumulated product M = sum_c (U_{k,c} * V_c) per output channel k
        for (int32_t k = 0; k < C_out; ++k) {
            alignas(64) float M_acc[16] = {0.0f};
            const float* U_k = U_weights + static_cast<size_t>(k) * C_in * 16;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            float32x4_t m0 = vdupq_n_f32(0.0f);
            float32x4_t m1 = vdupq_n_f32(0.0f);
            float32x4_t m2 = vdupq_n_f32(0.0f);
            float32x4_t m3 = vdupq_n_f32(0.0f);

            for (int32_t c = 0; c < C_in; ++c) {
                const float* u_ptr = U_k + c * 16;
                const float* v_ptr = V_tile.data() + c * 16;

                m0 = vmlaq_f32(m0, vld1q_f32(u_ptr + 0),  vld1q_f32(v_ptr + 0));
                m1 = vmlaq_f32(m1, vld1q_f32(u_ptr + 4),  vld1q_f32(v_ptr + 4));
                m2 = vmlaq_f32(m2, vld1q_f32(u_ptr + 8),  vld1q_f32(v_ptr + 8));
                m3 = vmlaq_f32(m3, vld1q_f32(u_ptr + 12), vld1q_f32(v_ptr + 12));
            }
            vst1q_f32(M_acc + 0,  m0);
            vst1q_f32(M_acc + 4,  m1);
            vst1q_f32(M_acc + 8,  m2);
            vst1q_f32(M_acc + 12, m3);
#elif defined(__AVX2__)
            __m256 m_lo = _mm256_setzero_ps();
            __m256 m_hi = _mm256_setzero_ps();
            for (int32_t c = 0; c < C_in; ++c) {
                const float* u_ptr = U_k + c * 16;
                const float* v_ptr = V_tile.data() + c * 16;
                m_lo = _mm256_fmadd_ps(_mm256_loadu_ps(u_ptr + 0), _mm256_loadu_ps(v_ptr + 0), m_lo);
                m_hi = _mm256_fmadd_ps(_mm256_loadu_ps(u_ptr + 8), _mm256_loadu_ps(v_ptr + 8), m_hi);
            }
            _mm256_store_ps(M_acc + 0, m_lo);
            _mm256_store_ps(M_acc + 8, m_hi);
#else
            for (int32_t c = 0; c < C_in; ++c) {
                const float* u_ptr = U_k + c * 16;
                const float* v_ptr = V_tile.data() + c * 16;
                for (int i = 0; i < 16; ++i) {
                    M_acc[i] += u_ptr[i] * v_ptr[i];
                }
            }
#endif
            // Inverse output transformation Y = A^T * M * A + bias
            float Y_patch[4];
            const float b_val = (bias != nullptr) ? bias[k] : 0.0f;
            transform_output_tile_2x2(M_acc, Y_patch, b_val);

            float* out_k = output + static_cast<size_t>(k) * H * W;
            const int32_t out_y0 = ty * 2;
            const int32_t out_x0 = tx * 2;

            if (out_y0 < H && out_x0 < W) {
                out_k[out_y0 * W + out_x0] = Y_patch[0];
            }
            if (out_y0 < H && out_x0 + 1 < W) {
                out_k[out_y0 * W + (out_x0 + 1)] = Y_patch[1];
            }
            if (out_y0 + 1 < H && out_x0 < W) {
                out_k[(out_y0 + 1) * W + out_x0] = Y_patch[2];
            }
            if (out_y0 + 1 < H && out_x0 + 1 < W) {
                out_k[(out_y0 + 1) * W + (out_x0 + 1)] = Y_patch[3];
            }
        }
    }
}

} // namespace stv::nn::winograd
