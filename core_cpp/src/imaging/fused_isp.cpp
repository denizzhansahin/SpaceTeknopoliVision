// core_cpp/src/imaging/fused_isp.cpp
#include "stv/imaging/fused_isp.hpp"
#include "stv/imaging/dsp_isp_engine.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace stv::imaging {

LetterboxMeta fused_isp_2_0_nchw(
    const uint8_t* __restrict src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t src_stride_bytes,
    float* __restrict dst_nchw,
    int32_t net_w,
    int32_t net_h,
    const float mean_rgb[3],
    const float std_rgb[3],
    const ISPEnhanceOptions& options,
    uint8_t pad_value,
    bool swap_rb
) noexcept {
    const LetterboxMeta meta = compute_letterbox_meta(src_w, src_h, net_w, net_h);
    const int64_t plane_size = static_cast<int64_t>(net_w) * net_h;

    float* dst_r = dst_nchw;
    float* dst_g = dst_nchw + plane_size;
    float* dst_b = dst_nchw + 2 * plane_size;

    float gamma[3], delta[3], pad_norm[3];
    for (int c = 0; c < 3; ++c) {
        gamma[c] = 1.0f / (255.0f * std_rgb[c]);
        delta[c] = -mean_rgb[c] / std_rgb[c];
        pad_norm[c] = static_cast<float>(pad_value) * gamma[c] + delta[c];
    }

    constexpr int32_t Q_SHIFT = 8;
    constexpr int32_t Q_ONE = 1 << Q_SHIFT;

    struct FusedISP2Scratchpad {
        std::vector<int32_t> x0;
        std::vector<int32_t> x1;
        std::vector<int32_t> wx0;
        std::vector<int32_t> wx1;
        std::vector<float> act_raw_r;
        std::vector<float> act_raw_g;
        std::vector<float> act_raw_b;
        std::vector<float> illum;
        std::vector<float> refl;

        void ensure_capacity(int32_t new_w, size_t act_size) {
            if (x0.size() < static_cast<size_t>(new_w)) {
                x0.resize(new_w);
                x1.resize(new_w);
                wx0.resize(new_w);
                wx1.resize(new_w);
            }
            if (act_raw_r.size() < act_size) {
                act_raw_r.resize(act_size);
                act_raw_g.resize(act_size);
                act_raw_b.resize(act_size);
                illum.resize(act_size);
                refl.resize(act_size);
            }
        }
    };
    static thread_local FusedISP2Scratchpad scratch;

    const int32_t act_w = meta.new_w;
    const int32_t act_h = meta.new_h;
    const size_t act_size = static_cast<size_t>(act_w) * act_h;

    scratch.ensure_capacity(meta.new_w, act_size);

    int32_t* x0_table = scratch.x0.data();
    int32_t* x1_table = scratch.x1.data();
    int32_t* wx0_table = scratch.wx0.data();
    int32_t* wx1_table = scratch.wx1.data();

    for (int32_t dx = 0; dx < meta.new_w; ++dx) {
        float u = (static_cast<float>(dx) + 0.5f) * meta.inv_scale - 0.5f;
        int32_t sx0 = static_cast<int32_t>(std::floor(u));
        float fx = std::clamp(u - static_cast<float>(sx0), 0.0f, 1.0f);
        int32_t wx1 = static_cast<int32_t>(fx * Q_ONE + 0.5f);
        x0_table[dx] = std::clamp(sx0, 0, src_w - 1) * 3;
        x1_table[dx] = std::clamp(sx0 + 1, 0, src_w - 1) * 3;
        wx1_table[dx] = wx1;
        wx0_table[dx] = Q_ONE - wx1;
    }

    const int c_idx_r = swap_rb ? 2 : 0;
    const int c_idx_g = 1;
    const int c_idx_b = swap_rb ? 0 : 2;
    const float inv_q16 = 1.0f / static_cast<float>(Q_ONE * Q_ONE);
    const float inv_255 = 1.0f / 255.0f;

    // Fast-path without Retinex: Single-Pass Bilinear
    if (!options.enable_retinex && !options.enable_pde) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (int32_t y_dst = 0; y_dst < net_h; ++y_dst) {
            const int64_t row_offset = static_cast<int64_t>(y_dst) * net_w;

            if (y_dst < meta.pad_y || y_dst >= (meta.pad_y + meta.new_h)) {
                std::fill_n(dst_r + row_offset, net_w, pad_norm[0]);
                std::fill_n(dst_g + row_offset, net_w, pad_norm[1]);
                std::fill_n(dst_b + row_offset, net_w, pad_norm[2]);
                continue;
            }

            if (meta.pad_x > 0) {
                std::fill_n(dst_r + row_offset, meta.pad_x, pad_norm[0]);
                std::fill_n(dst_g + row_offset, meta.pad_x, pad_norm[1]);
                std::fill_n(dst_b + row_offset, meta.pad_x, pad_norm[2]);
            }

            const int32_t right_pad_start = meta.pad_x + meta.new_w;
            if (right_pad_start < net_w) {
                const int32_t right_pad_len = net_w - right_pad_start;
                std::fill_n(dst_r + row_offset + right_pad_start, right_pad_len, pad_norm[0]);
                std::fill_n(dst_g + row_offset + right_pad_start, right_pad_len, pad_norm[1]);
                std::fill_n(dst_b + row_offset + right_pad_start, right_pad_len, pad_norm[2]);
            }

            const int32_t dy = y_dst - meta.pad_y;
            const float v = (static_cast<float>(dy) + 0.5f) * meta.inv_scale - 0.5f;
            const int32_t sy0 = static_cast<int32_t>(std::floor(v));
            const float fy = std::clamp(v - static_cast<float>(sy0), 0.0f, 1.0f);
            const int32_t wy1 = static_cast<int32_t>(fy * Q_ONE + 0.5f);
            const int32_t wy0 = Q_ONE - wy1;

            const uint8_t* row0 = src_bgr + static_cast<int64_t>(std::clamp(sy0, 0, src_h - 1)) * src_stride_bytes;
            const uint8_t* row1 = src_bgr + static_cast<int64_t>(std::clamp(sy0 + 1, 0, src_h - 1)) * src_stride_bytes;

            for (int32_t dx = 0; dx < meta.new_w; ++dx) {
                const int32_t x0 = x0_table[dx];
                const int32_t x1 = x1_table[dx];
                const int32_t w00 = wx0_table[dx] * wy0;
                const int32_t w01 = wx1_table[dx] * wy0;
                const int32_t w10 = wx0_table[dx] * wy1;
                const int32_t w11 = wx1_table[dx] * wy1;

                const int32_t sum_r = w00 * row0[x0 + c_idx_r] + w01 * row0[x1 + c_idx_r] +
                                      w10 * row1[x0 + c_idx_r] + w11 * row1[x1 + c_idx_r];
                const int32_t sum_g = w00 * row0[x0 + c_idx_g] + w01 * row0[x1 + c_idx_g] +
                                      w10 * row1[x0 + c_idx_g] + w11 * row1[x1 + c_idx_g];
                const int32_t sum_b = w00 * row0[x0 + c_idx_b] + w01 * row0[x1 + c_idx_b] +
                                      w10 * row1[x0 + c_idx_b] + w11 * row1[x1 + c_idx_b];

                const int64_t out_idx = row_offset + meta.pad_x + dx;
                dst_r[out_idx] = (static_cast<float>(sum_r) * inv_q16) * gamma[0] + delta[0];
                dst_g[out_idx] = (static_cast<float>(sum_g) * inv_q16) * gamma[1] + delta[1];
                dst_b[out_idx] = (static_cast<float>(sum_b) * inv_q16) * gamma[2] + delta[2];
            }
        }
        return meta;
    }

    // FusedISP 2.0: Optimized Zero-Allocation Retinex Preprocessing
    float* act_r = scratch.act_raw_r.data();
    float* act_g = scratch.act_raw_g.data();
    float* act_b = scratch.act_raw_b.data();
    float* illum_ptr = scratch.illum.data();
    float* refl_ptr = scratch.refl.data();

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t dy = 0; dy < act_h; ++dy) {
        const float v = (static_cast<float>(dy) + 0.5f) * meta.inv_scale - 0.5f;
        const int32_t sy0 = static_cast<int32_t>(std::floor(v));
        const float fy = std::clamp(v - static_cast<float>(sy0), 0.0f, 1.0f);
        const int32_t wy1 = static_cast<int32_t>(fy * Q_ONE + 0.5f);
        const int32_t wy0 = Q_ONE - wy1;

        const uint8_t* row0 = src_bgr + static_cast<int64_t>(std::clamp(sy0, 0, src_h - 1)) * src_stride_bytes;
        const uint8_t* row1 = src_bgr + static_cast<int64_t>(std::clamp(sy0 + 1, 0, src_h - 1)) * src_stride_bytes;
        const size_t act_row_idx = static_cast<size_t>(dy) * act_w;

        for (int32_t dx = 0; dx < act_w; ++dx) {
            const int32_t x0 = x0_table[dx];
            const int32_t x1 = x1_table[dx];
            const int32_t w00 = wx0_table[dx] * wy0;
            const int32_t w01 = wx1_table[dx] * wy0;
            const int32_t w10 = wx0_table[dx] * wy1;
            const int32_t w11 = wx1_table[dx] * wy1;

            const int32_t sum_r = w00 * row0[x0 + c_idx_r] + w01 * row0[x1 + c_idx_r] +
                                  w10 * row1[x0 + c_idx_r] + w11 * row1[x1 + c_idx_r];
            const int32_t sum_g = w00 * row0[x0 + c_idx_g] + w01 * row0[x1 + c_idx_g] +
                                  w10 * row1[x0 + c_idx_g] + w11 * row1[x1 + c_idx_g];
            const int32_t sum_b = w00 * row0[x0 + c_idx_b] + w01 * row0[x1 + c_idx_b] +
                                  w10 * row1[x0 + c_idx_b] + w11 * row1[x1 + c_idx_b];

            act_r[act_row_idx + dx] = (static_cast<float>(sum_r) * inv_q16) * inv_255;
            act_g[act_row_idx + dx] = (static_cast<float>(sum_g) * inv_q16) * inv_255;
            act_b[act_row_idx + dx] = (static_cast<float>(sum_b) * inv_q16) * inv_255;
        }
    }

    auto apply_channel_enhancement = [&](float* ch_ptr) {
        if (options.enable_retinex && options.retinex_weight > 1e-4f) {
            DifferentialISPEngine::fast_separable_gaussian_blur(
                ch_ptr, illum_ptr, act_w, act_h, options.blur_radius, 2.0f
            );
            DifferentialISPEngine::homomorphic_retinex_normalize(
                ch_ptr, illum_ptr, refl_ptr, act_size
            );
            const float w_orig = 1.0f - options.retinex_weight;
            const float w_refl = options.retinex_weight;
            for (size_t i = 0; i < act_size; ++i) {
                ch_ptr[i] = w_orig * ch_ptr[i] + w_refl * refl_ptr[i];
            }
        }
    };

    apply_channel_enhancement(act_r);
    apply_channel_enhancement(act_g);
    apply_channel_enhancement(act_b);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t y_dst = 0; y_dst < net_h; ++y_dst) {
        const int64_t row_offset = static_cast<int64_t>(y_dst) * net_w;

        if (y_dst < meta.pad_y || y_dst >= (meta.pad_y + meta.new_h)) {
            std::fill_n(dst_r + row_offset, net_w, pad_norm[0]);
            std::fill_n(dst_g + row_offset, net_w, pad_norm[1]);
            std::fill_n(dst_b + row_offset, net_w, pad_norm[2]);
            continue;
        }

        if (meta.pad_x > 0) {
            std::fill_n(dst_r + row_offset, meta.pad_x, pad_norm[0]);
            std::fill_n(dst_g + row_offset, meta.pad_x, pad_norm[1]);
            std::fill_n(dst_b + row_offset, meta.pad_x, pad_norm[2]);
        }

        const int32_t right_pad_start = meta.pad_x + meta.new_w;
        if (right_pad_start < net_w) {
            const int32_t right_pad_len = net_w - right_pad_start;
            std::fill_n(dst_r + row_offset + right_pad_start, right_pad_len, pad_norm[0]);
            std::fill_n(dst_g + row_offset + right_pad_start, right_pad_len, pad_norm[1]);
            std::fill_n(dst_b + row_offset + right_pad_start, right_pad_len, pad_norm[2]);
        }

        const int32_t dy = y_dst - meta.pad_y;
        const size_t act_row_idx = static_cast<size_t>(dy) * act_w;

        const float inv_std0 = 1.0f / std_rgb[0];
        const float inv_std1 = 1.0f / std_rgb[1];
        const float inv_std2 = 1.0f / std_rgb[2];

        for (int32_t dx = 0; dx < act_w; ++dx) {
            const int64_t out_idx = row_offset + meta.pad_x + dx;
            const size_t in_idx = act_row_idx + dx;

            const float px_r = act_r[in_idx] * 255.0f;
            const float px_g = act_g[in_idx] * 255.0f;
            const float px_b = act_b[in_idx] * 255.0f;

            dst_r[out_idx] = (px_r - mean_rgb[0]) * inv_std0;
            dst_g[out_idx] = (px_g - mean_rgb[1]) * inv_std1;
            dst_b[out_idx] = (px_b - mean_rgb[2]) * inv_std2;
        }
    }

    return meta;
}

LetterboxMeta fused_isp_cpu_q16_nchw(
    const uint8_t* __restrict src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t src_stride_bytes,
    float* __restrict dst_nchw,
    int32_t net_w,
    int32_t net_h,
    const float mean_rgb[3],
    const float std_rgb[3],
    uint8_t pad_value,
    bool swap_rb
) noexcept {
    ISPEnhanceOptions default_opts;
    return fused_isp_2_0_nchw(
        src_bgr, src_w, src_h, src_stride_bytes,
        dst_nchw, net_w, net_h,
        mean_rgb, std_rgb, default_opts, pad_value, swap_rb
    );
}

LetterboxMeta process_fused_isp(
    const uint8_t* src_bgr,
    int32_t src_w,
    int32_t src_h,
    stv::core::STVTensor& dst_tensor,
    const float mean_rgb[3],
    const float std_rgb[3],
    uint8_t pad_value,
    bool swap_rb,
    const ISPEnhanceOptions& options
) {
    int32_t net_h = 0;
    int32_t net_w = 0;

    if (dst_tensor.dim() == 4) {
        net_h = static_cast<int32_t>(dst_tensor.size(2));
        net_w = static_cast<int32_t>(dst_tensor.size(3));
    } else if (dst_tensor.dim() == 3) {
        net_h = static_cast<int32_t>(dst_tensor.size(1));
        net_w = static_cast<int32_t>(dst_tensor.size(2));
    }

    float* dst_ptr = dst_tensor.data<float>();
    return fused_isp_2_0_nchw(
        src_bgr, src_w, src_h, src_w * 3,
        dst_ptr, net_w, net_h,
        mean_rgb, std_rgb, options, pad_value, swap_rb
    );
}

} // namespace stv::imaging
