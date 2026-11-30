#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

/**
 * Computes separable 3x3 Scharr gradients:
 * Kx = [3, 10, 3]^T * [-1, 0, +1]
 * Ky = (Kx)^T
 * Produces horizontal gradient Gx, vertical gradient Gy, and magnitude M = sqrt(Gx^2 + Gy^2).
 */
void compute_scharr_gradients_simd(
    const uint8_t* src, int16_t* gx, int16_t* gy, float* mag,
    int32_t w, int32_t h
) noexcept;

/**
 * Canny edge detector with separable Scharr (or Sobel) operator:
 * 1. Scharr gradient computation (Gx, Gy, M)
 * 2. Trigonometric-free sector quantization (tan 22.5 deg = 0.41421356, tan 67.5 deg = 2.41421356)
 * 3. 4-direction Non-Maximum Suppression (NMS)
 * 4. Dual-threshold hysteresis edge linking with non-recursive stack
 *
 * edges_out: (H, W) uint8 binary edge map (0: background, 255: edge).
 */
void canny_edge_detector(
    const uint8_t* src, uint8_t* edges_out, int32_t w, int32_t h,
    float low_thresh, float high_thresh, bool use_scharr = true
) noexcept;

} // namespace stv::cv
