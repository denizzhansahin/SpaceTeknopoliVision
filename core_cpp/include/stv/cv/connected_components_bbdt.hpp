#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

/**
 * Geometric, topological, inertial, and Hu invariant moments of a connected component.
 */
struct ComponentStats {
    int32_t label_id{0};
    int32_t bbox_x{0};
    int32_t bbox_y{0};
    int32_t bbox_w{0};
    int32_t bbox_h{0};
    int64_t area{0};
    float centroid_x{0.0f};
    float centroid_y{0.0f};
    float orientation_rad{0.0f}; // [-pi/2, +pi/2]
    float eccentricity{0.0f};    // [0, 1] (0: circle, 1: line segment)
    float hu_moments[7]{0.0f};   // Scale and rotation invariant Hu moments (phi_1 ... phi_7)
};

/**
 * 2x2 Block-Based Connected Components Labeling (BBDT) + Full Inertial & Hu Moments:
 * Scans binary mask (0 for background, >0 for foreground) using path-compression Union-Find.
 *
 * binary_mask: (H, W) uint8 input.
 * labels_out: (H, W) int32 output buffer. 0 = background, 1..N = component IDs.
 * stats_out: output vector containing ComponentStats for each component passing min_area_filter.
 * min_area_filter: components with area < min_area_filter are suppressed to background (0).
 *
 * Returns total number of valid connected components.
 */
int32_t connected_components_with_moments(
    const uint8_t* binary_mask, int32_t* labels_out, int32_t w, int32_t h,
    std::vector<ComponentStats>& stats_out, int64_t min_area_filter = 1
);

} // namespace stv::cv
