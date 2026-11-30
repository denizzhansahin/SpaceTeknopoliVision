#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Neighborhood connectivity for watershed flooding.
 */
enum class WatershedConnectivity {
    FOUR = 4,
    EIGHT = 8
};

/**
 * Configuration parameters for marker-controlled watershed segmentation.
 */
struct WatershedParams {
    WatershedConnectivity connectivity{WatershedConnectivity::FOUR};
    int32_t boundary_label{-1};        // Sentinel label placed along separating watershed ridges
    bool produce_boundaries{true};     // If true, boundaries are marked with boundary_label (-1)
};

/**
 * Encapsulates the watershed output label map and region metadata.
 */
struct WatershedResult {
    std::vector<int32_t> labels;       // (H x W) segmented label map
    int32_t width{0};
    int32_t height{0};
    int32_t num_labels{0};             // Total distinct regions
};

/**
 * Executes priority immersion simulation watershed flooding on a topographic elevation map.
 * Starts from initial seed markers, expands frontiers in order of increasing elevation using
 * an O(N) hierarchical 256-bucket queue, and resolves boundary ridgelines.
 *
 * Parameters:
 *   elevation: (H x W) uint8 surface elevation (e.g. gradient magnitude or inverted distance).
 *   markers: (H x W) int32 seed markers (0: unlabeled/unknown, >0: region labels).
 *   width: Image width in pixels.
 *   height: Image height in pixels.
 *   params: Connectivity and boundary settings.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   WatershedResult with segmented regions and boundary lines.
 */
WatershedResult segment_watershed(
    const uint8_t* elevation,
    const int32_t* markers,
    int32_t width,
    int32_t height,
    const WatershedParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
