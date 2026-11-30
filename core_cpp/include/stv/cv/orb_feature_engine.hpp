#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for ORB (Oriented FAST and Rotated BRIEF).
 */
struct OrbParams {
    int32_t nfeatures{500};         // Maximum keypoint budget
    float scale_factor{1.2f};       // Pyramid scale ratio (1.2 default)
    int32_t nlevels{8};             // Number of pyramid octave levels
    int32_t fast_threshold{20};     // Base FAST intensity threshold
    int32_t patch_size{31};         // Local neighborhood diameter for orientation and patch
};

/**
 * Encapsulates the detected keypoints and 256-bit binary descriptors from ORB.
 */
struct OrbResult {
    std::vector<KeyPoint> keypoints;
    DescriptorMatrix descriptors;   // 32 bytes per keypoint (Hamming metric)
};

/**
 * Detects multi-scale FAST keypoints, assigns orientation via Intensity Centroid,
 * and extracts rotation-invariant rBRIEF binary descriptors.
 *
 * Parameters:
 *   gray: Row-strided borrowed view of single-channel uint8 grayscale image.
 *   params: Pyramid levels, scale factor, and feature count.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   OrbResult with keypoints and exactly aligned 256-bit binary descriptors.
 */
OrbResult detect_and_compute_orb(
    const ImageView<const uint8_t>& gray,
    const OrbParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Raw pointer convenience overload for ORB feature extraction.
 */
OrbResult detect_and_compute_orb(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes = 0,
    const OrbParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Computes the orientation angle of a square patch in degrees [-180, 180]
 * using the Intensity Centroid method: theta = atan2(m01, m10).
 */
float compute_intensity_centroid(
    const uint8_t* patch,
    int32_t patch_size,
    int32_t stride_bytes
) noexcept;

} // namespace stv::cv
