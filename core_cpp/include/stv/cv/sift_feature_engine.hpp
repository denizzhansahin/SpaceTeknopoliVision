#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for SIFT (Scale-Invariant Feature Transform).
 */
struct SiftParams {
    int32_t n_octaves{4};               // Number of scale octaves
    int32_t n_octave_layers{3};         // Number of layers per octave (S = 3)
    float contrast_threshold{0.04f};    // Low-contrast extrema rejection threshold
    float edge_threshold{10.0f};        // Principal curvature eigenvalue ratio threshold (r = 10)
    float sigma{1.6f};                  // Base Gaussian blur scale
};

/**
 * Encapsulates the detected keypoints and 128-D floating-point descriptors from SIFT.
 */
struct SiftResult {
    std::vector<KeyPoint> keypoints;
    DescriptorMatrix descriptors;       // 128 float32 values per keypoint (L2 metric)
};

/**
 * Detects scale-space extrema in a Difference-of-Gaussians (DoG) pyramid, performs
 * 3D sub-pixel Taylor refinement, assigns gradient orientations, and computes 128-D descriptors.
 *
 * Parameters:
 *   gray: Row-strided borrowed view of single-channel uint8 grayscale image.
 *   params: SIFT octaves, contrast/edge thresholds, and blur scale.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   SiftResult containing localized keypoints and normalized 128-D descriptors.
 */
SiftResult detect_and_compute_sift(
    const ImageView<const uint8_t>& gray,
    const SiftParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Raw pointer convenience overload for SIFT feature extraction.
 */
SiftResult detect_and_compute_sift(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes = 0,
    const SiftParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
