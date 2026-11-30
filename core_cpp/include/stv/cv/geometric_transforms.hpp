#pragma once

#include "stv/cv/types.hpp"
#include <cstddef>
#include <vector>

namespace stv::cv {

enum class InterpolationMode {
    Nearest,
    Bilinear
};

/**
 * Inverts a 2x3 affine transformation matrix:
 * [ a00 a01 tx ]
 * [ a10 a11 ty ]
 * Returns false if the 2x2 determinant is near zero.
 */
bool invert_affine_transform(const float* M_2x3, float* M_inv_2x3);

/**
 * Inverts a 3x3 projective homography matrix.
 * Returns false if singular.
 */
bool invert_perspective_transform(const float* H_3x3, float* H_inv_3x3);

/**
 * 2x3 Affine transformation with inverse mapping and bilinear interpolation.
 * src: pointer to input image (H, W, C) row-major float
 * dst: pointer to output image (H, W, C) row-major float
 * M_2x3: 6 floats [a00, a01, tx, a10, a11, ty]
 */
void warp_affine(const float* src, float* dst,
                 int width, int height, int channels,
                 const float* M_2x3,
                 InterpolationMode interp = InterpolationMode::Bilinear,
                 float border_value = 0.0f);

/**
 * 3x3 Projective Homography transformation with inverse mapping and bilinear interpolation.
 * src: pointer to input image (H, W, C) row-major float
 * dst: pointer to output image (H, W, C) row-major float
 * H_3x3: 9 floats in row-major
 */
void warp_perspective(const float* src, float* dst,
                      int width, int height, int channels,
                      const float* H_3x3,
                      InterpolationMode interp = InterpolationMode::Bilinear,
                      float border_value = 0.0f);

/**
 * Computes the Summed-Area Table (Integral Image) in O(W*H):
 * integral[y * (width + 1) + x] = sum_{j < y, i < x} src[j * width + i]
 * Output integral buffer must have size (height + 1) * (width + 1).
 */
void compute_integral_image(const float* src, float* integral, int width, int height);

/**
 * Queries rectangular region sum [x1, y1] to [x2, y2] (inclusive) in O(1) time.
 * Uses the (height + 1) * (width + 1) integral image.
 */
float query_integral_rect(const float* integral, int width, int height,
                          int x1, int y1, int x2, int y2);

} // namespace stv::cv
