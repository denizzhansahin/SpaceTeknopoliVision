#include "stv/cv/adaptive_threshold.hpp"
#include "stv/cv/integral_tensor.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>

namespace stv::cv {

uint8_t compute_otsu_threshold(const uint8_t* src, size_t total_pixels,
                               uint8_t* dst_optional) noexcept {
    if (!src || total_pixels == 0) return 128;

    // 256-bin histogram
    uint32_t hist[256];
    std::memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < total_pixels; ++i) {
        hist[src[i]]++;
    }

    const double inv_total = 1.0 / static_cast<double>(total_pixels);
    double p[256];
    double total_mean = 0.0;
    for (int i = 0; i < 256; ++i) {
        p[i] = static_cast<double>(hist[i]) * inv_total;
        total_mean += static_cast<double>(i) * p[i];
    }

    double max_sigma_b2 = -1.0;
    uint8_t best_thresh = 128;

    double omega0 = 0.0;
    double mean0_num = 0.0;

    for (int t = 0; t < 256; ++t) {
        omega0 += p[t];
        if (omega0 <= 0.0) continue;
        const double omega1 = 1.0 - omega0;
        if (omega1 <= 0.0) break;

        mean0_num += static_cast<double>(t) * p[t];
        const double mu0 = mean0_num / omega0;
        const double mu1 = (total_mean - mean0_num) / omega1;

        const double diff = mu0 - mu1;
        const double sigma_b2 = omega0 * omega1 * diff * diff;

        if (sigma_b2 > max_sigma_b2) {
            max_sigma_b2 = sigma_b2;
            best_thresh = static_cast<uint8_t>(t);
        }
    }

    if (dst_optional) {
        for (size_t i = 0; i < total_pixels; ++i) {
            dst_optional[i] = (src[i] > best_thresh) ? 255 : 0;
        }
    }

    return best_thresh;
}

uint8_t compute_kapur_entropy_threshold(const uint8_t* src, size_t total_pixels,
                                        uint8_t* dst_optional) noexcept {
    if (!src || total_pixels == 0) return 128;

    uint32_t hist[256];
    std::memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < total_pixels; ++i) {
        hist[src[i]]++;
    }

    const double inv_total = 1.0 / static_cast<double>(total_pixels);
    double p[256];
    for (int i = 0; i < 256; ++i) {
        p[i] = static_cast<double>(hist[i]) * inv_total;
    }

    double max_entropy = -1e9;
    uint8_t best_thresh = 128;

    for (int t = 0; t < 255; ++t) {
        double w0 = 0.0;
        for (int i = 0; i <= t; ++i) w0 += p[i];
        const double w1 = 1.0 - w0;
        if (w0 <= 1e-9 || w1 <= 1e-9) continue;

        double h0 = 0.0;
        for (int i = 0; i <= t; ++i) {
            if (p[i] > 1e-12) {
                const double p_norm = p[i] / w0;
                h0 -= p_norm * std::log(p_norm);
            }
        }

        double h1 = 0.0;
        for (int i = t + 1; i < 256; ++i) {
            if (p[i] > 1e-12) {
                const double p_norm = p[i] / w1;
                h1 -= p_norm * std::log(p_norm);
            }
        }

        const double total_h = h0 + h1;
        if (total_h > max_entropy) {
            max_entropy = total_h;
            best_thresh = static_cast<uint8_t>(t);
        }
    }

    if (dst_optional) {
        for (size_t i = 0; i < total_pixels; ++i) {
            dst_optional[i] = (src[i] > best_thresh) ? 255 : 0;
        }
    }

    return best_thresh;
}

void adaptive_threshold_sauvola_o1(const uint8_t* src, uint8_t* dst,
                                   int32_t w, int32_t h, int32_t radius,
                                   float k, float R) noexcept {
    if (!src || !dst || w <= 0 || h <= 0) return;

    const int32_t int_w = w + 1;
    const int32_t int_h = h + 1;

    std::vector<int64_t> s1(int_w * int_h, 0);
    std::vector<int64_t> s2(int_w * int_h, 0);
    compute_integral_s1_s2(src, w, h, w, s1.data(), s2.data());

    for (int32_t y = 0; y < h; ++y) {
        const int32_t y1 = std::max(0, y - radius);
        const int32_t y2 = std::min(h - 1, y + radius);

        for (int32_t x = 0; x < w; ++x) {
            const int32_t x1 = std::max(0, x - radius);
            const int32_t x2 = std::min(w - 1, x + radius);

            float mean = 0.0f;
            float var = 0.0f;
            query_box_moments(s1.data(), s2.data(), int_w, x1, y1, x2, y2, mean, var);

            const float std_dev = std::sqrt(var);
            float thresh;
            if (std_dev < 5.0f) {
                // Flat uniform region: bright is foreground, dark is background
                thresh = (mean > R) ? 0.0f : 255.0f;
            } else {
                thresh = mean * (1.0f + k * (std_dev / R - 1.0f));
            }

            const uint8_t pixel_val = src[y * w + x];
            dst[y * w + x] = (static_cast<float>(pixel_val) >= thresh) ? 255 : 0;
        }
    }
}

} // namespace stv::cv
