#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

struct RegionProperties {
    int label{0};
    int area{0};
    int min_x{0};
    int min_y{0};
    int max_x{0};
    int max_y{0};
    float centroid_x{0.0f};
    float centroid_y{0.0f};
    float orientation{0.0f}; // Principal orientation angle in radians
};

/**
 * Converts sRGB float [0.0, 1.0] to CIE 1976 L*a*b* under D65 illuminant.
 * rgb: (H, W, 3) float [0, 1]
 * lab: (H, W, 3) float with L* in [0, 100], a* in [-128, 127], b* in [-128, 127]
 */
void rgb_to_cielab(const float* rgb, float* lab, int width, int height);

/**
 * Computes CIE 1976 perceptual color difference Delta E*ab:
 * Delta E = sqrt((L1 - L2)^2 + (a1 - a2)^2 + (b1 - b2)^2)
 */
float compute_delta_e_cielab(float L1, float a1, float b1,
                             float L2, float a2, float b2);

/**
 * Converts sRGB float [0.0, 1.0] to HSV:
 * H in [0, 360), S in [0, 1], V in [0, 1]
 */
void rgb_to_hsv(const float* rgb, float* hsv, int width, int height);

/**
 * Converts sRGB float [0.0, 1.0] to YCbCr (ITU-R BT.601 standard):
 * Y in [0, 1], Cb in [-0.5, 0.5], Cr in [-0.5, 0.5]
 */
void rgb_to_ycbcr(const float* rgb, float* ycbcr, int width, int height);

/**
 * Two-pass Disjoint-Set Union-Find Connected Components Labeling (CCL).
 * binary_mask: (H, W) uint8 (0 for background, >0 for foreground)
 * labels: (H, W) int output (0 for background, 1..N for components)
 * connectivity_8: true for 8-connectivity, false for 4-connectivity
 * Returns number of connected components.
 */
int connected_components(const uint8_t* binary_mask, int* labels,
                         int width, int height, bool connectivity_8 = true);

/**
 * Extracts geometric region properties (Bounding Box, Area, Centroid, Principal Orientation)
 * for each labeled component in O(N).
 */
std::vector<RegionProperties> extract_region_properties(const int* labels,
                                                       int width, int height,
                                                       int num_labels);

} // namespace stv::cv
