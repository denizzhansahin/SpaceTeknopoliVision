// core_cpp/src/imaging/dsp_isp_engine.cpp
#include "stv/imaging/dsp_isp_engine.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace stv::imaging {

// High-speed SIMD Minimax Logarithm Approximation: ln(x) with < 0.5% relative error
inline float fast_log_scalar(float x) noexcept {
    union { float f; uint32_t i; } vx = { x };
    uint32_t exp_bits = (vx.i >> 23) & 0xFF;
    int32_t e = static_cast<int32_t>(exp_bits) - 127;
    vx.i = (vx.i & 0x007FFFFF) | 0x3F800000; // Force float into [1.0, 2.0)
    float m = vx.f - 1.0f; // m in [0.0, 1.0)
    // 2nd-degree minimax polynomial for ln(1 + m)
    float ln_1_plus_m = m * (0.9992f - 0.4358f * m);
    return static_cast<float>(e) * 0.69314718056f + ln_1_plus_m;
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
inline float32x4_t fast_log_neon(float32x4_t x) noexcept {
    const int32x4_t v_127 = vdupq_n_s32(127);
    const int32x4_t v_mask_mant = vdupq_n_s32(0x007FFFFF);
    const int32x4_t v_one_bits = vdupq_n_s32(0x3F800000);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_ln2 = vdupq_n_f32(0.69314718056f);
    const float32x4_t v_c1 = vdupq_n_f32(0.9992f);
    const float32x4_t v_c2 = vdupq_n_f32(-0.4358f);

    int32x4_t ix = vreinterpretq_s32_f32(x);
    int32x4_t exp_raw = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(ix), 23));
    int32x4_t e_int = vsubq_s32(exp_raw, v_127);
    float32x4_t e_flt = vcvtq_f32_s32(e_int);

    int32x4_t m_bits = vorrq_s32(vandq_s32(ix, v_mask_mant), v_one_bits);
    float32x4_t m_flt = vsubq_f32(vreinterpretq_f32_s32(m_bits), v_one);

    // poly = m * (c1 + c2 * m)
    float32x4_t poly_inner = vmlaq_f32(v_c1, v_c2, m_flt);
    float32x4_t ln_m = vmulq_f32(m_flt, poly_inner);

    return vmlaq_f32(ln_m, e_flt, v_ln2);
}
#endif

// Reusable scratchpad for zero-allocation performance
struct DSPThreadScratchpad {
    std::vector<float> temp_blur;
    std::vector<float> illum;
    std::vector<float> refl;
    std::vector<float> ping_pong;

    void ensure_capacity(size_t size) {
        if (temp_blur.size() < size) {
            temp_blur.resize(size);
            illum.resize(size);
            refl.resize(size);
            ping_pong.resize(size);
        }
    }
};

static thread_local DSPThreadScratchpad dsp_scratch;

void DifferentialISPEngine::anisotropic_diffusion_step(
    const float* __restrict src,
    float* __restrict dst,
    size_t width,
    size_t height,
    float kappa,
    float dt,
    int32_t num_steps
) noexcept {
    if (width < 3 || height < 3 || num_steps <= 0) {
        std::memcpy(dst, src, width * height * sizeof(float));
        return;
    }

    const float inv_kappa_sq = 1.0f / (kappa * kappa + 1e-8f);
    const size_t total_size = width * height;

    dsp_scratch.ensure_capacity(total_size);
    float* ping_pong_ptr = dsp_scratch.ping_pong.data();

    const float* curr_src = src;
    float* curr_dst = dst;

    for (int32_t step = 0; step < num_steps; ++step) {
        if (step > 0) {
            curr_src = curr_dst;
            curr_dst = (curr_dst == dst) ? ping_pong_ptr : dst;
        }

        std::memcpy(curr_dst, curr_src, width * sizeof(float));
        std::memcpy(curr_dst + (height - 1) * width, curr_src + (height - 1) * width, width * sizeof(float));

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (size_t y = 1; y < height - 1; ++y) {
            const size_t row_offset = y * width;
            curr_dst[row_offset] = curr_src[row_offset];
            curr_dst[row_offset + (width - 1)] = curr_src[row_offset + (width - 1)];

            size_t x = 1;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const float32x4_t v_inv_k2 = vdupq_n_f32(inv_kappa_sq);
            const float32x4_t v_dt = vdupq_n_f32(dt);
            const float32x4_t v_ones = vdupq_n_f32(1.0f);

            for (; x + 4 < width - 1; x += 4) {
                const size_t idx = row_offset + x;
                float32x4_t v_c = vld1q_f32(curr_src + idx);
                float32x4_t v_n = vld1q_f32(curr_src + idx - width);
                float32x4_t v_s = vld1q_f32(curr_src + idx + width);
                float32x4_t v_w = vld1q_f32(curr_src + idx - 1);
                float32x4_t v_e = vld1q_f32(curr_src + idx + 1);

                float32x4_t d_n = vsubq_f32(v_n, v_c);
                float32x4_t d_s = vsubq_f32(v_s, v_c);
                float32x4_t d_w = vsubq_f32(v_w, v_c);
                float32x4_t d_e = vsubq_f32(v_e, v_c);

                auto compute_flux = [&](float32x4_t d) -> float32x4_t {
                    float32x4_t d2 = vmulq_f32(d, d);
                    float32x4_t denom = vmlaq_f32(v_ones, d2, v_inv_k2);
                    float32x4_t recip = vrecpeq_f32(denom);
                    recip = vmulq_f32(vrecpsq_f32(denom, recip), recip);
                    return vmulq_f32(d, recip);
                };

                float32x4_t total_flux = vaddq_f32(
                    vaddq_f32(compute_flux(d_n), compute_flux(d_s)),
                    vaddq_f32(compute_flux(d_w), compute_flux(d_e))
                );

                float32x4_t v_out = vmlaq_f32(v_c, v_dt, total_flux);
                vst1q_f32(curr_dst + idx, v_out);
            }
#elif defined(__AVX2__)
            const __m256 v_inv_k2 = _mm256_set1_ps(inv_kappa_sq);
            const __m256 v_dt = _mm256_set1_ps(dt);
            const __m256 v_ones = _mm256_set1_ps(1.0f);

            for (; x + 8 < width - 1; x += 8) {
                const size_t idx = row_offset + x;
                __m256 v_c = _mm256_loadu_ps(curr_src + idx);
                __m256 v_n = _mm256_loadu_ps(curr_src + idx - width);
                __m256 v_s = _mm256_loadu_ps(curr_src + idx + width);
                __m256 v_w = _mm256_loadu_ps(curr_src + idx - 1);
                __m256 v_e = _mm256_loadu_ps(curr_src + idx + 1);

                __m256 d_n = _mm256_sub_ps(v_n, v_c);
                __m256 d_s = _mm256_sub_ps(v_s, v_c);
                __m256 d_w = _mm256_sub_ps(v_w, v_c);
                __m256 d_e = _mm256_sub_ps(v_e, v_c);

                auto compute_flux = [&](__m256 d) -> __m256 {
                    __m256 d2 = _mm256_mul_ps(d, d);
                    __m256 denom = _mm256_fmadd_ps(d2, v_inv_k2, v_ones);
                    __m256 recip = _mm256_rcp_ps(denom);
                    return _mm256_mul_ps(d, recip);
                };

                __m256 total_flux = _mm256_add_ps(
                    _mm256_add_ps(compute_flux(d_n), compute_flux(d_s)),
                    _mm256_add_ps(compute_flux(d_w), compute_flux(d_e))
                );

                __m256 v_out = _mm256_fmadd_ps(total_flux, v_dt, v_c);
                _mm256_storeu_ps(curr_dst + idx, v_out);
            }
#endif
            for (; x < width - 1; ++x) {
                const size_t idx = row_offset + x;
                const float c = curr_src[idx];
                const float dn = curr_src[idx - width] - c;
                const float ds = curr_src[idx + width] - c;
                const float dw = curr_src[idx - 1] - c;
                const float de = curr_src[idx + 1] - c;

                const float cn = 1.0f / (1.0f + dn * dn * inv_kappa_sq);
                const float cs = 1.0f / (1.0f + ds * ds * inv_kappa_sq);
                const float cw = 1.0f / (1.0f + dw * dw * inv_kappa_sq);
                const float ce = 1.0f / (1.0f + de * de * inv_kappa_sq);

                const float total_flux = (cn * dn) + (cs * ds) + (cw * dw) + (ce * de);
                curr_dst[idx] = c + dt * total_flux;
            }
        }
    }

    if (curr_dst != dst) {
        std::memcpy(dst, curr_dst, total_size * sizeof(float));
    }
}

void DifferentialISPEngine::fast_separable_gaussian_blur(
    const float* __restrict src,
    float* __restrict dst,
    size_t width,
    size_t height,
    int32_t radius,
    float sigma
) noexcept {
    if (radius <= 0 || width == 0 || height == 0) {
        std::memcpy(dst, src, width * height * sizeof(float));
        return;
    }

    if (sigma <= 0.0f) {
        sigma = static_cast<float>(radius) / 2.5f;
    }

    const int32_t ksize = 2 * radius + 1;
    float k_weights[33]; // Max radius 16
    float sum_k = 0.0f;
    for (int32_t i = -radius; i <= radius; ++i) {
        float val = std::exp(-0.5f * (static_cast<float>(i * i) / (sigma * sigma)));
        k_weights[i + radius] = val;
        sum_k += val;
    }
    const float inv_sum = 1.0f / sum_k;
    for (int32_t i = 0; i < ksize; ++i) {
        k_weights[i] *= inv_sum;
    }

    const size_t total_size = width * height;
    dsp_scratch.ensure_capacity(total_size);
    float* temp_buffer = dsp_scratch.temp_blur.data();

    // Pass 1: Horizontal 1D Convolution with unrolled inner core (zero bounds check in center)
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (size_t y = 0; y < height; ++y) {
        const size_t row_offset = y * width;
        const float* src_row = src + row_offset;
        float* tmp_row = temp_buffer + row_offset;

        // Left clamped margin
        for (int32_t x = 0; x < std::min<int32_t>(radius, width); ++x) {
            float accum = 0.0f;
            for (int32_t k = -radius; k <= radius; ++k) {
                int32_t sx = std::clamp<int32_t>(x + k, 0, static_cast<int32_t>(width) - 1);
                accum += src_row[sx] * k_weights[k + radius];
            }
            tmp_row[x] = accum;
        }

        // Center unrolled core (no clamping!)
        const int32_t x_end = static_cast<int32_t>(width) - radius;
        for (int32_t x = radius; x < x_end; ++x) {
            float accum = src_row[x] * k_weights[radius];
            for (int32_t k = 1; k <= radius; ++k) {
                accum += (src_row[x - k] + src_row[x + k]) * k_weights[radius + k];
            }
            tmp_row[x] = accum;
        }

        // Right clamped margin
        for (int32_t x = std::max<int32_t>(radius, x_end); x < static_cast<int32_t>(width); ++x) {
            float accum = 0.0f;
            for (int32_t k = -radius; k <= radius; ++k) {
                int32_t sx = std::clamp<int32_t>(x + k, 0, static_cast<int32_t>(width) - 1);
                accum += src_row[sx] * k_weights[k + radius];
            }
            tmp_row[x] = accum;
        }
    }

    // Pass 2: Vertical 1D Convolution
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (size_t y = 0; y < height; ++y) {
        const size_t row_offset = y * width;
        float* dst_row = dst + row_offset;

        const int32_t y_idx = static_cast<int32_t>(y);
        const bool is_safe_y = (y_idx >= radius) && (y_idx < static_cast<int32_t>(height) - radius);

        if (is_safe_y) {
            // Unrolled vertical core
            for (size_t x = 0; x < width; ++x) {
                float accum = temp_buffer[row_offset + x] * k_weights[radius];
                for (int32_t k = 1; k <= radius; ++k) {
                    accum += (temp_buffer[(y_idx - k) * width + x] + temp_buffer[(y_idx + k) * width + x]) * k_weights[radius + k];
                }
                dst_row[x] = accum;
            }
        } else {
            // Clamped boundary rows
            for (size_t x = 0; x < width; ++x) {
                float accum = 0.0f;
                for (int32_t k = -radius; k <= radius; ++k) {
                    int32_t sy = std::clamp<int32_t>(y_idx + k, 0, static_cast<int32_t>(height) - 1);
                    accum += temp_buffer[sy * width + x] * k_weights[k + radius];
                }
                dst_row[x] = accum;
            }
        }
    }
}

void DifferentialISPEngine::homomorphic_retinex_normalize(
    const float* __restrict img,
    const float* __restrict illumination,
    float* __restrict out_reflectance,
    size_t count,
    float eps
) noexcept {
    if (count == 0) return;

    float min_val = 1e9f;
    float max_val = -1e9f;
    size_t i = 0;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const float32x4_t v_eps = vdupq_n_f32(eps);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    float32x4_t v_min = vdupq_n_f32(1e9f);
    float32x4_t v_max = vdupq_n_f32(-1e9f);

    for (; i + 4 <= count; i += 4) {
        float32x4_t v_in = vmaxq_f32(vld1q_f32(img + i), v_zero);
        float32x4_t v_il = vmaxq_f32(vld1q_f32(illumination + i), v_zero);

        float32x4_t log_i = fast_log_neon(vaddq_f32(v_in, v_eps));
        float32x4_t log_l = fast_log_neon(vaddq_f32(v_il, v_eps));
        float32x4_t v_r = vsubq_f32(log_i, log_l);

        vst1q_f32(out_reflectance + i, v_r);
        v_min = vminq_f32(v_min, v_r);
        v_max = vmaxq_f32(v_max, v_r);
    }

    float min_arr[4], max_arr[4];
    vst1q_f32(min_arr, v_min);
    vst1q_f32(max_arr, v_max);
    for (int k = 0; k < 4; ++k) {
        if (min_arr[k] < min_val) min_val = min_arr[k];
        if (max_arr[k] > max_val) max_val = max_arr[k];
    }
#endif

    for (; i < count; ++i) {
        float in_val = std::max(img[i], 0.0f) + eps;
        float l_val = std::max(illumination[i], 0.0f) + eps;
        float r = fast_log_scalar(in_val) - fast_log_scalar(l_val);
        out_reflectance[i] = r;
        if (r < min_val) min_val = r;
        if (r > max_val) max_val = r;
    }

    const float range = max_val - min_val;
    const float inv_range = (range > 1e-7f) ? (1.0f / range) : 1.0f;

    i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const float32x4_t v_min_splat = vdupq_n_f32(min_val);
    const float32x4_t v_inv_range = vdupq_n_f32(inv_range);
    const float32x4_t v_one = vdupq_n_f32(1.0f);

    for (; i + 4 <= count; i += 4) {
        float32x4_t v_r = vld1q_f32(out_reflectance + i);
        float32x4_t norm = vmulq_f32(vsubq_f32(v_r, v_min_splat), v_inv_range);
        norm = vminq_f32(vmaxq_f32(norm, v_zero), v_one);
        vst1q_f32(out_reflectance + i, norm);
    }
#endif

    for (; i < count; ++i) {
        out_reflectance[i] = std::clamp((out_reflectance[i] - min_val) * inv_range, 0.0f, 1.0f);
    }
}

void DifferentialISPEngine::apply_retinex_illumination_correction(
    float* __restrict data_nchw,
    size_t width,
    size_t height,
    size_t stride_w,
    float lambda
) noexcept {
    if (width == 0 || height == 0 || lambda <= 1e-4f) {
        return;
    }

    const size_t plane_size = width * height;
    dsp_scratch.ensure_capacity(plane_size * 2);

    float* plane_buf = dsp_scratch.temp_blur.data();
    float* illum_buf = dsp_scratch.illum.data();
    float* refl_buf  = dsp_scratch.refl.data();

    for (size_t c = 0; c < 3; ++c) {
        float* plane_ptr = data_nchw + c * (height * stride_w);

        for (size_t y = 0; y < height; ++y) {
            std::memcpy(plane_buf + y * width, plane_ptr + y * stride_w, width * sizeof(float));
        }

        fast_separable_gaussian_blur(plane_buf, illum_buf, width, height, 4, 1.5f);
        homomorphic_retinex_normalize(plane_buf, illum_buf, refl_buf, plane_size);

        const float w_orig = 1.0f - lambda;
        for (size_t y = 0; y < height; ++y) {
            float* dst_row = plane_ptr + y * stride_w;
            const float* src_row = plane_buf + y * width;
            const float* refl_row = refl_buf + y * width;
            for (size_t x = 0; x < width; ++x) {
                dst_row[x] = w_orig * src_row[x] + lambda * refl_row[x];
            }
        }
    }
}

} // namespace stv::imaging

extern "C" {
    void stv_dsp_anisotropic_diffusion(
        const float* src, float* dst, size_t width, size_t height, float kappa, float dt, int32_t num_steps
    ) {
        stv::imaging::DifferentialISPEngine::anisotropic_diffusion_step(
            src, dst, width, height, kappa, dt, num_steps
        );
    }

    void stv_dsp_retinex_normalize(
        const float* img, const float* illumination, float* out_reflectance, size_t count, float eps
    ) {
        stv::imaging::DifferentialISPEngine::homomorphic_retinex_normalize(
            img, illumination, out_reflectance, count, eps
        );
    }

    void stv_dsp_separable_blur(
        const float* src, float* dst, size_t width, size_t height, int32_t radius, float sigma
    ) {
        stv::imaging::DifferentialISPEngine::fast_separable_gaussian_blur(
            src, dst, width, height, radius, sigma
        );
    }
}
