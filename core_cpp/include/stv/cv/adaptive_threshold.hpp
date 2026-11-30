#pragma once

#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * Computes optimal global threshold using Otsu's Between-Class Variance Maximization.
 * If dst_optional is non-null, writes the binarized image (0 or 255).
 * Returns the calculated threshold in uint8 [0, 255].
 */
uint8_t compute_otsu_threshold(const uint8_t* src, size_t total_pixels,
                               uint8_t* dst_optional = nullptr) noexcept;

/**
 * Computes optimal threshold using Kapur's Maximum Shannon Entropy criterion.
 * If dst_optional is non-null, writes the binarized image (0 or 255).
 * Returns the calculated threshold in uint8 [0, 255].
 */
uint8_t compute_kapur_entropy_threshold(const uint8_t* src, size_t total_pixels,
                                        uint8_t* dst_optional = nullptr) noexcept;

/**
 * O(1) Local Sauvola & Wolf adaptive thresholding powered by IntegralTensor.
 * T(x, y) = mean * (1 + k * (std / R - 1)).
 * src: Input grayscale image [H, W].
 * dst: Output binary image [H, W] (0 or 255).
 * radius: Local window radius.
 * k: Sauvola parameter (typically 0.2 to 0.5).
 * R: Dynamic range (typically 128 for 8-bit images).
 */
void adaptive_threshold_sauvola_o1(const uint8_t* src, uint8_t* dst,
                                   int32_t w, int32_t h, int32_t radius,
                                   float k, float R = 128.0f) noexcept;

} // namespace stv::cv
