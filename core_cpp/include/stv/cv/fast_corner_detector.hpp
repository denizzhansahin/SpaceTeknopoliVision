#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for FAST corner detection.
 */
struct FastParams {
    int32_t threshold{20};          // Intensity difference threshold (tau)
    int32_t arc_length{9};          // Minimum contiguous arc length (FAST-9 default)
    bool nonmax_suppression{true};  // 3x3 local response non-maximum suppression
    int32_t max_keypoints{0};       // Maximum keypoints to return (0 = unlimited, >0 = top-K by response)
};

/**
 * Detects corner keypoints using the accelerated segment test (FAST-n) on a 16-pixel Bresenham circle.
 * Employs 4-compass-point early rejection (pixels 0, 4, 8, 12) and exact corner response scoring:
 *   V(p) = max( max_bright min(I(pi) - Ip), max_dark min(Ip - I(pi)) )
 *
 * Parameters:
 *   gray: Row-strided borrowed view of single-channel uint8 grayscale image.
 *   params: Detection thresholds, arc length, and NMS options.
 *   scratch: Optional linear scratch arena for temporary corner score grid.
 *
 * Returns:
 *   Vector of detected KeyPoint structures with subpixel-compatible coordinates and response scores.
 */
std::vector<KeyPoint> detect_fast(
    const ImageView<const uint8_t>& gray,
    const FastParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Raw pointer convenience overload for FAST corner detector.
 */
std::vector<KeyPoint> detect_fast(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes = 0,
    const FastParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
