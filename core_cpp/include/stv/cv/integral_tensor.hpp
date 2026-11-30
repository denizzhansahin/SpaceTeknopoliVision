#pragma once

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <cmath>

namespace stv::cv {

/**
 * Computes single-pass 1st order sum table (S1) and 2nd order square energy table (S2).
 * Output buffers s1 and s2 must have size (w + 1) * (h + 1).
 * Leading row (y = 0) and leading column (x = 0) are padded with zeros.
 */
void compute_integral_s1_s2(const uint8_t* src, int32_t w, int32_t h, int32_t stride,
                            int64_t* s1, int64_t* s2) noexcept;

/**
 * Single-pass integral computation for 32-bit floating point arrays.
 * Output buffers s1 and s2 must have size (w + 1) * (h + 1).
 */
void compute_integral_f32(const float* src, int32_t w, int32_t h, int32_t stride,
                          double* s1, double* s2) noexcept;

/**
 * Queries O(1) box moments (mean and variance) for any window [x1, x2] x [y1, y2].
 * Coordinates are 0-indexed inclusive: 0 <= x1 <= x2 < w, 0 <= y1 <= y2 < h.
 * int_w is the width of the integral buffer: (w + 1).
 */
inline void query_box_moments(const int64_t* s1, const int64_t* s2, int32_t int_w,
                              int32_t x1, int32_t y1, int32_t x2, int32_t y2,
                              float& mean, float& variance) noexcept {
    // Integral coordinate mapping: (x + 1, y + 1)
    const int32_t ix1 = x1;
    const int32_t iy1 = y1;
    const int32_t ix2 = x2 + 1;
    const int32_t iy2 = y2 + 1;

    const int64_t a = s1[iy2 * int_w + ix2];
    const int64_t b = s1[iy1 * int_w + ix2];
    const int64_t c = s1[iy2 * int_w + ix1];
    const int64_t d = s1[iy1 * int_w + ix1];
    const int64_t sum1 = a - b - c + d;

    const int64_t a2 = s2[iy2 * int_w + ix2];
    const int64_t b2 = s2[iy1 * int_w + ix2];
    const int64_t c2 = s2[iy2 * int_w + ix1];
    const int64_t d2 = s2[iy1 * int_w + ix1];
    const int64_t sum2 = a2 - b2 - c2 + d2;

    const int64_t count = static_cast<int64_t>(x2 - x1 + 1) * static_cast<int64_t>(y2 - y1 + 1);
    if (count <= 0) {
        mean = 0.0f;
        variance = 0.0f;
        return;
    }

    const double inv_count = 1.0 / static_cast<double>(count);
    const double m = static_cast<double>(sum1) * inv_count;
    const double var = (static_cast<double>(sum2) * inv_count) - (m * m);

    mean = static_cast<float>(m);
    variance = static_cast<float>(std::max(0.0, var));
}

} // namespace stv::cv
