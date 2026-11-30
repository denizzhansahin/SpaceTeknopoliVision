#include "stv/cv/guided_bilateral_filter.hpp"
#include "stv/cv/integral_tensor.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace stv::cv {

void guided_filter_o1_f32(const float* guide_I, const float* src_P, float* dst_Q,
                          int32_t w, int32_t h, int32_t radius, float eps) noexcept {
    if (!guide_I || !src_P || !dst_Q || w <= 0 || h <= 0) return;

    const int32_t total = w * h;
    const int32_t int_w = w + 1;
    const int32_t int_h = h + 1;

    // Allocate integral buffers
    std::vector<double> int_I(int_w * int_h, 0.0);
    std::vector<double> int_II(int_w * int_h, 0.0);
    std::vector<double> int_P(int_w * int_h, 0.0);
    std::vector<double> int_IP(int_w * int_h, 0.0);

    // Compute I, II, P, IP pixel-wise
    std::vector<float> IP(total);
    for (int32_t i = 0; i < total; ++i) {
        IP[i] = guide_I[i] * src_P[i];
    }

    compute_integral_f32(guide_I, w, h, w, int_I.data(), int_II.data());

    // Single integral for P and IP
    std::vector<double> dummy(int_w * int_h, 0.0);
    compute_integral_f32(src_P, w, h, w, int_P.data(), dummy.data());
    compute_integral_f32(IP.data(), w, h, w, int_IP.data(), dummy.data());

    // Step 1: Compute a and b coefficients
    std::vector<float> a(total, 0.0f);
    std::vector<float> b(total, 0.0f);

    auto query_box = [&](const double* int_buf, int32_t x1, int32_t y1, int32_t x2, int32_t y2) -> double {
        return int_buf[(y2 + 1) * int_w + (x2 + 1)]
             - int_buf[y1 * int_w + (x2 + 1)]
             - int_buf[(y2 + 1) * int_w + x1]
             + int_buf[y1 * int_w + x1];
    };

    for (int32_t y = 0; y < h; ++y) {
        const int32_t y1 = std::max(0, y - radius);
        const int32_t y2 = std::min(h - 1, y + radius);

        for (int32_t x = 0; x < w; ++x) {
            const int32_t x1 = std::max(0, x - radius);
            const int32_t x2 = std::min(w - 1, x + radius);
            const double N = static_cast<double>((x2 - x1 + 1) * (y2 - y1 + 1));
            const double inv_N = 1.0 / N;

            const double mean_I = query_box(int_I.data(), x1, y1, x2, y2) * inv_N;
            const double mean_II = query_box(int_II.data(), x1, y1, x2, y2) * inv_N;
            const double mean_P = query_box(int_P.data(), x1, y1, x2, y2) * inv_N;
            const double mean_IP = query_box(int_IP.data(), x1, y1, x2, y2) * inv_N;

            const double var_I = mean_II - mean_I * mean_I;
            const double cov_IP = mean_IP - mean_I * mean_P;

            const float a_val = static_cast<float>(cov_IP / (var_I + eps));
            const float b_val = static_cast<float>(mean_P - a_val * mean_I);

            const int32_t idx = y * w + x;
            a[idx] = a_val;
            b[idx] = b_val;
        }
    }

    // Step 2: Compute mean_a and mean_b
    std::vector<double> int_a(int_w * int_h, 0.0);
    std::vector<double> int_b(int_w * int_h, 0.0);
    compute_integral_f32(a.data(), w, h, w, int_a.data(), dummy.data());
    compute_integral_f32(b.data(), w, h, w, int_b.data(), dummy.data());

    for (int32_t y = 0; y < h; ++y) {
        const int32_t y1 = std::max(0, y - radius);
        const int32_t y2 = std::min(h - 1, y + radius);

        for (int32_t x = 0; x < w; ++x) {
            const int32_t x1 = std::max(0, x - radius);
            const int32_t x2 = std::min(w - 1, x + radius);
            const double inv_N = 1.0 / static_cast<double>((x2 - x1 + 1) * (y2 - y1 + 1));

            const float mean_a = static_cast<float>(query_box(int_a.data(), x1, y1, x2, y2) * inv_N);
            const float mean_b = static_cast<float>(query_box(int_b.data(), x1, y1, x2, y2) * inv_N);

            const int32_t idx = y * w + x;
            dst_Q[idx] = mean_a * guide_I[idx] + mean_b;
        }
    }
}

void bilateral_filter_simd_u8(const uint8_t* src, uint8_t* dst,
                              int32_t w, int32_t h, int32_t radius,
                              float sigma_space, float sigma_color) noexcept {
    if (!src || !dst || w <= 0 || h <= 0) return;

    // Precompute spatial Gaussian kernel
    const int32_t ksize = 2 * radius + 1;
    std::vector<float> space_weights(ksize * ksize);
    const float two_sigma_s2 = 2.0f * sigma_space * sigma_space;

    for (int32_t dy = -radius; dy <= radius; ++dy) {
        for (int32_t dx = -radius; dx <= radius; ++dx) {
            const float r2 = static_cast<float>(dx * dx + dy * dy);
            space_weights[(dy + radius) * ksize + (dx + radius)] = std::exp(-r2 / two_sigma_s2);
        }
    }

    // Precompute 256-entry radiometric color LUT
    float color_lut[256];
    const float two_sigma_c2 = 2.0f * sigma_color * sigma_color;
    for (int32_t diff = 0; diff < 256; ++diff) {
        color_lut[diff] = std::exp(-static_cast<float>(diff * diff) / two_sigma_c2);
    }

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const uint8_t center_val = src[y * w + x];
            float sum_val = 0.0f;
            float sum_weight = 0.0f;

            for (int32_t dy = -radius; dy <= radius; ++dy) {
                const int32_t ny = y + dy;
                if (ny < 0 || ny >= h) continue;

                for (int32_t dx = -radius; dx <= radius; ++dx) {
                    const int32_t nx = x + dx;
                    if (nx < 0 || nx >= w) continue;

                    const uint8_t neighbor_val = src[ny * w + nx];
                    const int32_t diff = std::abs(static_cast<int32_t>(center_val) - static_cast<int32_t>(neighbor_val));

                    const float w_s = space_weights[(dy + radius) * ksize + (dx + radius)];
                    const float w_c = color_lut[diff];
                    const float weight = w_s * w_c;

                    sum_val += static_cast<float>(neighbor_val) * weight;
                    sum_weight += weight;
                }
            }

            dst[y * w + x] = static_cast<uint8_t>(std::clamp(std::round(sum_val / (sum_weight + 1e-7f)), 0.0f, 255.0f));
        }
    }
}

} // namespace stv::cv
