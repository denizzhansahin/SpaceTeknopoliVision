#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for SURF (Speeded-Up Robust Features).
 */
struct SurfParams {
    float hessian_threshold{100.0f};    // Extrema threshold for approximate Hessian determinant
    int32_t n_octaves{4};               // Number of scale pyramid octaves
    int32_t n_octave_layers{4};         // Scale layers per octave
    bool upright{false};                // If true, skips orientation calculation (Upright-SURF)
};

/**
 * Encapsulates detected keypoints and 64-D floating-point descriptors from SURF.
 */
struct SurfResult {
    std::vector<KeyPoint> keypoints;
    DescriptorMatrix descriptors;       // 64 float32 values per keypoint (L2 metric)
};

/**
 * Extracts scale-invariant features using box-filter approximate Hessian determinants
 * over an integral image representation, assigns Haar wavelet orientations,
 * and extracts 64-D sub-region wavelet descriptors.
 *
 * Parameters:
 *   gray: Row-strided borrowed view of single-channel uint8 grayscale image.
 *   params: Hessian threshold, octaves, and upright mode.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   SurfResult containing localized keypoints and 64-D unit-normalized descriptors.
 */
SurfResult detect_and_compute_surf(
    const ImageView<const uint8_t>& gray,
    const SurfParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Raw pointer convenience overload for SURF feature extraction.
 */
SurfResult detect_and_compute_surf(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes = 0,
    const SurfParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
