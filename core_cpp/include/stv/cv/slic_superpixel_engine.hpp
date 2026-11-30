#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for SLIC (Simple Linear Iterative Clustering) superpixels.
 */
struct SlicParams {
    int32_t num_superpixels{200};      // Target number of superpixels K
    float compactness{10.0f};          // Compactness factor m (higher = more regular, lower = adheres to edges)
    int32_t max_iterations{5};         // Number of k-means clustering iterations (default 5)
    int32_t min_element_size{16};      // Minimum island size for connectivity enforcement
};

/**
 * Encapsulates the superpixel segmentation output.
 */
struct SlicResult {
    std::vector<int32_t> labels;       // (H x W) superpixel index in 0 .. num_superpixels - 1
    int32_t width{0};
    int32_t height{0};
    int32_t num_superpixels{0};        // Actual number of contiguous superpixels after post-processing
};

/**
 * Generates superpixels from an interleaved (H x W x 3) uint8 RGB image
 * using SLIC clustering in CIELab-xy space with connectivity enforcement.
 *
 * Parameters:
 *   rgb: Interleaved (H x W x 3) uint8 RGB image buffer.
 *   width: Image width in pixels.
 *   height: Image height in pixels.
 *   params: Target superpixel count, compactness, and iteration bounds.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   SlicResult containing contiguous superpixel labels.
 */
SlicResult segment_slic(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const SlicParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
