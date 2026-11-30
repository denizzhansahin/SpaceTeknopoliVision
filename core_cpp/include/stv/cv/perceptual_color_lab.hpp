#pragma once

#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * Converts sRGB [0, 255] interleaved (H, W, 3) to CIE L*a*b* under D65 standard illuminant.
 * Output dst_lab is (H, W, 3) float with L* in [0, 100], a* in [-128, 127], b* in [-128, 127].
 */
void rgb_to_cielab_simd(const uint8_t* src_rgb, float* dst_lab, int32_t w, int32_t h) noexcept;

/**
 * Converts sRGB [0, 255] interleaved (H, W, 3) to HSV float:
 * H in [0, 360), S in [0, 1], V in [0, 1].
 */
void rgb_to_hsv_simd(const uint8_t* src_rgb, float* dst_hsv, int32_t w, int32_t h) noexcept;

/**
 * Computes exact CIEDE2000 (Delta E_00) color difference between two Lab colors.
 * Fully models chroma-dependent weighting, hue-rotation term (R_T), and neutral gray compensation.
 */
float compute_ciede2000_distance(float L1, float a1, float b1,
                                 float L2, float a2, float b2) noexcept;

} // namespace stv::cv
