#pragma once

#include "stv/cv/types.hpp"
#include <cstdint>

#include <vector>

namespace stv::cv {


/**
 * Pyramidal Inverse-Compositional Lucas-Kanade Optical Flow:
 * 1. Constructs multi-level Gaussian image pyramid (max_level: e.g. 3 or 4).
 * 2. Solves Gauss-Newton iterations using the inverse structure tensor of the template patch.
 * 3. Enforces Forward-Backward consistency check to eliminate occluded or lost feature points.
 *
 * prev_img, next_img: (H, W) uint8 grayscale images.
 * prev_pts: vector of 2D coordinates in prev_img.
 * next_pts: output vector of tracked 2D coordinates in next_img.
 * status_out: output vector of flags (1: successfully tracked, 0: occluded / lost).
 * win_size: patch window size (must be odd, e.g. 15 or 21).
 * max_level: number of pyramid levels (0: single level, 3: 4 pyramid levels).
 */
void calc_optical_flow_pyr_lk(
    const uint8_t* prev_img, const uint8_t* next_img, int32_t w, int32_t h,
    const std::vector<Point2f>& prev_pts, std::vector<Point2f>& next_pts,
    std::vector<uint8_t>& status_out, int32_t win_size = 15, int32_t max_level = 3
);

} // namespace stv::cv
