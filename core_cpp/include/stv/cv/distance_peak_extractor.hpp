#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for EDT local maxima and watershed marker extraction.
 */
struct DistancePeakParams {
    float min_distance{5.0f};          // Minimum Euclidean distance between selected peaks (NMS radius)
    float min_peak_height{2.0f};       // Absolute minimum EDT value to qualify as a peak
    float relative_threshold{0.3f};    // Fraction of maximum EDT distance: height >= relative_threshold * max_edt
    float min_prominence{0.0f};        // Saddle-based prominence threshold (0.0 to disable)
};

/**
 * Represents an extracted peak center point.
 */
struct PeakPoint {
    float x{0.0f};
    float y{0.0f};
    float value{0.0f};                 // Distance value at peak (distance to boundary / inscribed radius)
    int32_t label_id{0};               // Assigned watershed marker ID (1, 2, ...)
};

/**
 * Result of distance peak extraction containing peak list and watershed marker map.
 */
struct PeakResult {
    std::vector<PeakPoint> peaks;
    std::vector<int32_t> marker_map;   // (H x W) 2D buffer of int32 labels (0 = background/unknown, 1..K = peak markers)
    int32_t width{0};
    int32_t height{0};
    float max_distance{0.0f};
};

/**
 * Extracts object center peaks from an exact Euclidean Distance Transform map,
 * resolves flat plateaus via centroid reduction, applies greedy spatial NMS,
 * and formats an integer marker map ready for watershed segmentation.
 *
 * Parameters:
 *   edt_map: Continuous (H x W) float distance transform buffer.
 *   width: Image width in pixels.
 *   height: Image height in pixels.
 *   params: Peak selection parameters.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   PeakResult with detected peak list and synthesized watershed marker map.
 */
PeakResult extract_distance_peaks(
    const float* edt_map,
    int32_t width,
    int32_t height,
    const DistancePeakParams& params = {},
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
