#include "stv/cv/perceptual_color_lab.hpp"
#include <cmath>
#include <algorithm>

namespace stv::cv {

namespace {

inline float srgb_to_linear(float c) {
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float f_xyz(float t) {
    constexpr float delta = 6.0f / 29.0f;
    constexpr float delta3 = delta * delta * delta;
    if (t > delta3) {
        return std::cbrt(t);
    }
    return t / (3.0f * delta * delta) + (4.0f / 29.0f);
}

constexpr float deg2rad(float d) { return d * (3.14159265358979323846f / 180.0f); }
constexpr float rad2deg(float r) { return r * (180.0f / 3.14159265358979323846f); }

} // anonymous namespace

void rgb_to_cielab_simd(const uint8_t* src_rgb, float* dst_lab, int32_t w, int32_t h) noexcept {
    if (!src_rgb || !dst_lab || w <= 0 || h <= 0) return;

    constexpr float Xn = 0.95047f;
    constexpr float Yn = 1.00000f;
    constexpr float Zn = 1.08883f;

    const int32_t total = w * h;
    for (int32_t i = 0; i < total; ++i) {
        const float r = srgb_to_linear(static_cast<float>(src_rgb[i * 3 + 0]) / 255.0f);
        const float g = srgb_to_linear(static_cast<float>(src_rgb[i * 3 + 1]) / 255.0f);
        const float b = srgb_to_linear(static_cast<float>(src_rgb[i * 3 + 2]) / 255.0f);

        const float X = 0.4124564f * r + 0.3575761f * g + 0.1804375f * b;
        const float Y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
        const float Z = 0.0193339f * r + 0.1191920f * g + 0.9503041f * b;

        const float fx = f_xyz(X / Xn);
        const float fy = f_xyz(Y / Yn);
        const float fz = f_xyz(Z / Zn);

        dst_lab[i * 3 + 0] = 116.0f * fy - 16.0f;
        dst_lab[i * 3 + 1] = 500.0f * (fx - fy);
        dst_lab[i * 3 + 2] = 200.0f * (fy - fz);
    }
}

void rgb_to_hsv_simd(const uint8_t* src_rgb, float* dst_hsv, int32_t w, int32_t h) noexcept {
    if (!src_rgb || !dst_hsv || w <= 0 || h <= 0) return;

    const int32_t total = w * h;
    for (int32_t i = 0; i < total; ++i) {
        const float r = static_cast<float>(src_rgb[i * 3 + 0]) / 255.0f;
        const float g = static_cast<float>(src_rgb[i * 3 + 1]) / 255.0f;
        const float b = static_cast<float>(src_rgb[i * 3 + 2]) / 255.0f;

        const float cmax = std::max({r, g, b});
        const float cmin = std::min({r, g, b});
        const float delta = cmax - cmin;

        float h_val = 0.0f;
        if (delta > 1e-6f) {
            if (cmax == r) {
                h_val = 60.0f * std::fmod(((g - b) / delta), 6.0f);
            } else if (cmax == g) {
                h_val = 60.0f * (((b - r) / delta) + 2.0f);
            } else {
                h_val = 60.0f * (((r - g) / delta) + 4.0f);
            }
            if (h_val < 0.0f) h_val += 360.0f;
        }

        const float s_val = (cmax > 1e-6f) ? (delta / cmax) : 0.0f;
        const float v_val = cmax;

        dst_hsv[i * 3 + 0] = h_val;
        dst_hsv[i * 3 + 1] = s_val;
        dst_hsv[i * 3 + 2] = v_val;
    }
}

float compute_ciede2000_distance(float L1, float a1, float b1,
                                 float L2, float a2, float b2) noexcept {
    const float kL = 1.0f, kC = 1.0f, kH = 1.0f;

    const float C1 = std::sqrt(a1 * a1 + b1 * b1);
    const float C2 = std::sqrt(a2 * a2 + b2 * b2);
    const float C_bar = (C1 + C2) * 0.5f;

    const float C_bar7 = std::pow(C_bar, 7.0f);
    const float G = 0.5f * (1.0f - std::sqrt(C_bar7 / (C_bar7 + 6103515625.0f))); // 25^7

    const float a1_prime = (1.0f + G) * a1;
    const float a2_prime = (1.0f + G) * a2;

    const float C1_prime = std::sqrt(a1_prime * a1_prime + b1 * b1);
    const float C2_prime = std::sqrt(a2_prime * a2_prime + b2 * b2);

    float h1_prime = rad2deg(std::atan2(b1, a1_prime));
    if (h1_prime < 0.0f) h1_prime += 360.0f;
    float h2_prime = rad2deg(std::atan2(b2, a2_prime));
    if (h2_prime < 0.0f) h2_prime += 360.0f;

    const float delta_L_prime = L2 - L1;
    const float delta_C_prime = C2_prime - C1_prime;

    float delta_h_prime = 0.0f;
    if (C1_prime * C2_prime > 1e-6f) {
        const float diff = h2_prime - h1_prime;
        if (std::abs(diff) <= 180.0f) {
            delta_h_prime = diff;
        } else if (diff > 180.0f) {
            delta_h_prime = diff - 360.0f;
        } else {
            delta_h_prime = diff + 360.0f;
        }
    }
    const float delta_H_prime = 2.0f * std::sqrt(C1_prime * C2_prime) * std::sin(deg2rad(delta_h_prime * 0.5f));

    const float L_bar_prime = (L1 + L2) * 0.5f;
    const float C_bar_prime = (C1_prime + C2_prime) * 0.5f;

    float h_bar_prime = 0.0f;
    if (C1_prime * C2_prime > 1e-6f) {
        const float diff = std::abs(h1_prime - h2_prime);
        if (diff <= 180.0f) {
            h_bar_prime = (h1_prime + h2_prime) * 0.5f;
        } else {
            if (h1_prime + h2_prime < 360.0f) {
                h_bar_prime = (h1_prime + h2_prime + 360.0f) * 0.5f;
            } else {
                h_bar_prime = (h1_prime + h2_prime - 360.0f) * 0.5f;
            }
        }
    } else {
        h_bar_prime = h1_prime + h2_prime;
    }

    const float T = 1.0f
                  - 0.17f * std::cos(deg2rad(h_bar_prime - 30.0f))
                  + 0.24f * std::cos(deg2rad(2.0f * h_bar_prime))
                  + 0.32f * std::cos(deg2rad(3.0f * h_bar_prime + 6.0f))
                  - 0.20f * std::cos(deg2rad(4.0f * h_bar_prime - 63.0f));

    const float delta_theta = 30.0f * std::exp(-std::pow((h_bar_prime - 275.0f) / 25.0f, 2.0f));
    const float C_bar_prime7 = std::pow(C_bar_prime, 7.0f);
    const float R_C = 2.0f * std::sqrt(C_bar_prime7 / (C_bar_prime7 + 6103515625.0f));
    const float S_L = 1.0f + (0.015f * std::pow(L_bar_prime - 50.0f, 2.0f)) / std::sqrt(20.0f + std::pow(L_bar_prime - 50.0f, 2.0f));
    const float S_C = 1.0f + 0.045f * C_bar_prime;
    const float S_H = 1.0f + 0.015f * C_bar_prime * T;
    const float R_T = -std::sin(deg2rad(2.0f * delta_theta)) * R_C;

    const float term_L = delta_L_prime / (kL * S_L);
    const float term_C = delta_C_prime / (kC * S_C);
    const float term_H = delta_H_prime / (kH * S_H);

    const float de2 = term_L * term_L + term_C * term_C + term_H * term_H + R_T * term_C * term_H;
    return std::sqrt(std::max(0.0f, de2));
}

} // namespace stv::cv
