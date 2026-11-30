#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for BRIEF (Binary Robust Independent Elementary Features).
 */
struct BriefParams {
    int32_t descriptor_bytes{32};   // Byte length (16 = 128 bits, 32 = 256 bits, 64 = 512 bits)
    int32_t patch_size{31};         // Local neighborhood square diameter (default 31x31)
    bool drop_border_keypoints{true}; // If true, drops keypoints whose patch extends past boundary
};

/**
 * Computes deterministic binary descriptors for a collection of 2D keypoints.
 * Uses Gaussian point-pair tests packed into bytes (8 bits per byte, little-endian):
 *   tau(p; x, y) = 1 if I(p + x) < I(p + y) else 0
 *
 * Parameters:
 *   gray: Row-strided borrowed view of single-channel uint8 grayscale image.
 *   keypoints: Input list of detected keypoint locations.
 *   descriptors: Output DescriptorMatrix populated with binary descriptors.
 *   params: Descriptor bit size and patch configuration.
 *   scratch: Optional linear scratch arena for temporary smoothed canvas.
 *
 * Returns:
 *   Vector of valid keypoints that correspond exactly 1-to-1 with the rows in descriptors.
 */
std::vector<KeyPoint> compute_brief(
    const ImageView<const uint8_t>& gray,
    const std::vector<KeyPoint>& keypoints,
    DescriptorMatrix& descriptors,
    const BriefParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Raw pointer convenience overload for BRIEF descriptor extraction.
 */
std::vector<KeyPoint> compute_brief(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes,
    const std::vector<KeyPoint>& keypoints,
    DescriptorMatrix& descriptors,
    const BriefParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
