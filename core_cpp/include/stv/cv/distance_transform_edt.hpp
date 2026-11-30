#pragma once

#include <cstdint>
#include <vector>
#include <utility>

namespace stv::cv {

/**
 * Felzenszwalb-Huttenlocher O(N) Exact 2D Euclidean Distance Transform:
 * Computes exact L2 distance from every foreground pixel (mask > 0) to the nearest background pixel (mask == 0).
 *
 * binary_mask: (H, W) uint8 input (0: background, >0: foreground).
 * dist_out: (H, W) float output buffer containing exact Euclidean distance in pixels.
 * w, h: image width and height.
 */
void compute_exact_edt_2d(
    const uint8_t* binary_mask, float* dist_out, int32_t w, int32_t h
) noexcept;

/**
 * Extracts object center watershed seeds from local maxima of the distance transform map.
 * Returns vector of (x, y) pixel coordinates of detected seeds.
 */
std::vector<std::pair<int32_t, int32_t>> extract_watershed_seeds(
    const float* dist_map, int32_t w, int32_t h,
    float min_dist = 5.0f, float min_peak_val = 2.0f
);

} // namespace stv::cv
