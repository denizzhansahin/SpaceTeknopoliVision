#pragma once

#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * Contrast Limited Adaptive Histogram Equalization (CLAHE).
 * Partitions image into tiles_x x tiles_y grids, clips histogram at clip_limit,
 * redistributes excess mass, computes local CDFs, and applies bilinear tile interpolation.
 */
void apply_clahe_u8(const uint8_t* src, uint8_t* dst,
                    int32_t w, int32_t h,
                    int32_t tiles_x = 8, int32_t tiles_y = 8,
                    float clip_limit = 2.5f) noexcept;

} // namespace stv::cv
