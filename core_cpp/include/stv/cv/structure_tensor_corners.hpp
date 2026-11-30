#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

struct KeyPoint2f {
    float x{0.0f};
    float y{0.0f};
    float response{0.0f};
};

/**
 * Shi-Tomasi & Harris Corner Detector with 2D Taylor-Hessian Sub-Pixel Peak Refinement:
 * 1. Computes local structure tensor M = [ A  C ]
 *                                       [ C  B ]
 *    where A = sum(Ix^2), B = sum(Iy^2), C = sum(Ix*Iy).
 * 2. Evaluates Shi-Tomasi minimum eigenvalue lambda_min = 0.5 * (A + B - sqrt((A - B)^2 + 4C^2)).
 * 3. Finds local maxima above quality_level * max_response.
 * 4. Resolves sub-pixel shift delta* = -H_R^{-1} * grad(R) using analytical 2D Taylor expansion.
 * 5. Applies spatial non-maximum suppression with min_distance.
 *
 * Returns list of detected sub-pixel keypoints up to max_corners.
 */
std::vector<KeyPoint2f> detect_subpixel_corners_shitomasi(
    const uint8_t* src, int32_t w, int32_t h,
    int32_t max_corners = 500, float quality_level = 0.01f, float min_distance = 8.0f
);

} // namespace stv::cv
