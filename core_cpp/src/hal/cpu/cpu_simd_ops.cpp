// core_cpp/src/hal/cpu/cpu_simd_ops.cpp
#include "stv/hal/cpu_simd_ops.hpp"

#include <cmath>
#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
#elif defined(__aarch64__)
    #include <arm_neon.h>
#endif

namespace stv::hal::cpu {

void winograd_filter_transform_2x2_3x3(const float* __restrict g, float* __restrict U) noexcept {
    // T = g * G^T (size 3x4)
    float T[3 * 4];
    for (int i = 0; i < 3; ++i) {
        const float g0 = g[i * 3 + 0];
        const float g1 = g[i * 3 + 1];
        const float g2 = g[i * 3 + 2];

        T[i * 4 + 0] = g0;
        T[i * 4 + 1] = 0.5f * (g0 + g1 + g2);
        T[i * 4 + 2] = 0.5f * (g0 - g1 + g2);
        T[i * 4 + 3] = g2;
    }

    // U = G * T (size 4x4)
    for (int j = 0; j < 4; ++j) {
        const float t0 = T[0 * 4 + j];
        const float t1 = T[1 * 4 + j];
        const float t2 = T[2 * 4 + j];

        U[0 * 4 + j] = t0;
        U[1 * 4 + j] = 0.5f * (t0 + t1 + t2);
        U[2 * 4 + j] = 0.5f * (t0 - t1 + t2);
        U[3 * 4 + j] = t2;
    }
}

void winograd_data_transform_2x2_3x3(const float* __restrict d, float* __restrict V) noexcept {
    // T = B^T * d (size 4x4)
    float T[4 * 4];
    for (int j = 0; j < 4; ++j) {
        const float d0 = d[0 * 4 + j];
        const float d1 = d[1 * 4 + j];
        const float d2 = d[2 * 4 + j];
        const float d3 = d[3 * 4 + j];

        T[0 * 4 + j] = d0 - d2;
        T[1 * 4 + j] = d1 + d2;
        T[2 * 4 + j] = d2 - d1;
        T[3 * 4 + j] = d1 - d3;
    }

    // V = T * B (size 4x4)
    for (int i = 0; i < 4; ++i) {
        const float t0 = T[i * 4 + 0];
        const float t1 = T[i * 4 + 1];
        const float t2 = T[i * 4 + 2];
        const float t3 = T[i * 4 + 3];

        V[i * 4 + 0] = t0 - t2;
        V[i * 4 + 1] = t1 + t2;
        V[i * 4 + 2] = t2 - t1;
        V[i * 4 + 3] = t1 - t3;
    }
}

void winograd_output_transform_2x2_3x3(const float* __restrict M, float* __restrict Y) noexcept {
    // T = A^T * M (size 2x4)
    float T[2 * 4];
    for (int j = 0; j < 4; ++j) {
        const float m0 = M[0 * 4 + j];
        const float m1 = M[1 * 4 + j];
        const float m2 = M[2 * 4 + j];
        const float m3 = M[3 * 4 + j];

        T[0 * 4 + j] = m0 + m1 + m2;
        T[1 * 4 + j] = m1 - m2 - m3;
    }

    // Y = T * A (size 2x2)
    for (int i = 0; i < 2; ++i) {
        const float t0 = T[i * 4 + 0];
        const float t1 = T[i * 4 + 1];
        const float t2 = T[i * 4 + 2];
        const float t3 = T[i * 4 + 3];

        Y[i * 2 + 0] = t0 + t1 + t2;
        Y[i * 2 + 1] = t1 - t2 - t3;
    }
}

void winograd_conv2d_patch_2x2_3x3(
    const float* __restrict d_4x4,
    const float* __restrict g_3x3,
    float* __restrict y_2x2
) noexcept {
    float U[16];
    float V[16];
    float M[16];

    winograd_filter_transform_2x2_3x3(g_3x3, U);
    winograd_data_transform_2x2_3x3(d_4x4, V);

    // 16 elementwise multiplications
    for (int i = 0; i < 16; ++i) {
        M[i] = U[i] * V[i];
    }

    winograd_output_transform_2x2_3x3(M, y_2x2);
}

void direct_conv2d_patch_2x2_3x3(
    const float* __restrict d_4x4,
    const float* __restrict g_3x3,
    float* __restrict y_2x2
) noexcept {
    for (int out_y = 0; out_y < 2; ++out_y) {
        for (int out_x = 0; out_x < 2; ++out_x) {
            float sum = 0.0f;
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    sum += d_4x4[(out_y + ky) * 4 + (out_x + kx)] * g_3x3[ky * 3 + kx];
                }
            }
            y_2x2[out_y * 2 + out_x] = sum;
        }
    }
}

void simd_vector_fma_f32(
    float* __restrict dst,
    const float* __restrict a,
    const float* __restrict b,
    size_t count
) noexcept {
    size_t i = 0;

#if defined(__aarch64__)
    for (; i + 4 <= count; i += 4) {
        float32x4_t d = vld1q_f32(dst + i);
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        d = vfmaq_f32(d, va, vb);
        vst1q_f32(dst + i, d);
    }
#elif defined(__AVX2__)
    for (; i + 8 <= count; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        d = _mm256_fmadd_ps(va, vb, d);
        _mm256_storeu_ps(dst + i, d);
    }
#endif

    // Remainder
    for (; i < count; ++i) {
        dst[i] += a[i] * b[i];
    }
}

void simd_rmsnorm_f32(
    const float* __restrict x,
    const float* __restrict gamma,
    float* __restrict y,
    size_t dim,
    float eps
) noexcept {
    float sum_sq = 0.0f;
    size_t i = 0;

#if defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, vx, vx);
    }
    sum_sq = vaddvq_f32(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(vx, vx, acc);
    }
    // Horizontal reduction of __m256
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum_sq = _mm_cvtss_f32(sum4);
#endif

    for (; i < dim; ++i) {
        sum_sq += x[i] * x[i];
    }

    const float mean_sq = sum_sq / static_cast<float>(dim);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

    i = 0;
#if defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv_rms);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vg = vld1q_f32(gamma + i);
        float32x4_t vy = vmulq_f32(vmulq_f32(vx, vinv), vg);
        vst1q_f32(y + i, vy);
    }
#elif defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv_rms);
    for (; i + 8 <= dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vg = _mm256_loadu_ps(gamma + i);
        __m256 vy = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg);
        _mm256_storeu_ps(y + i, vy);
    }
#endif

    for (; i < dim; ++i) {
        y[i] = x[i] * inv_rms * gamma[i];
    }
}

} // namespace stv::hal::cpu
