#pragma once

#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * O(1) complexity Guided Image Filter with Ridge Regression regularization.
 * guide_I: Guide image (grayscale float [0, 1] or normalized).
 * src_P: Source/filtering input image.
 * dst_Q: Filtered output image.
 * radius: Local window radius (window width = 2 * radius + 1).
 * eps: Regularization parameter epsilon (e.g. 1e-3f).
 */
void guided_filter_o1_f32(const float* guide_I, const float* src_P, float* dst_Q,
                          int32_t w, int32_t h, int32_t radius, float eps) noexcept;

/**
 * Fast Bilateral Filter with 256-element radiometric lookup table (LUT).
 * Preserves high-contrast edges while smoothing interior noise.
 */
void bilateral_filter_simd_u8(const uint8_t* src, uint8_t* dst,
                              int32_t w, int32_t h, int32_t radius,
                              float sigma_space, float sigma_color) noexcept;

} // namespace stv::cv
