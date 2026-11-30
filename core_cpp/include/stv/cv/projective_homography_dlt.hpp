#pragma once

#include "stv/cv/pyramidal_lk_optical_flow.hpp" // For Point2f
#include <cstdint>
#include <vector>

namespace stv::cv {

/**
 * Robust Projective Homography Estimation (H in SL(3)):
 * Uses Hartley isotropic pre-conditioning, Direct Linear Transformation (DLT),
 * and PROSAC / RANSAC outlier rejection.
 *
 * src_pts, dst_pts: corresponding point pairs (at least 4 required).
 * H_out: (3x3) row-major homography matrix mapping src -> dst.
 * inlier_mask: output binary mask (1: inlier, 0: outlier).
 * ransac_thresh: maximum symmetric transfer error in pixels (default: 3.0f).
 *
 * Returns true if valid homography found with at least 4 inliers.
 */
bool estimate_homography_prosac(
    const std::vector<Point2f>& src_pts, const std::vector<Point2f>& dst_pts,
    float H_out[9], std::vector<uint8_t>& inlier_mask, float ransac_thresh = 3.0f
);

/**
 * Bilinear Perspective Warping:
 * Warps source image onto destination canvas using 3x3 projective homography H.
 * Evaluates inverse mapping x_src ~ H^{-1} * x_dst with bilinear sub-pixel interpolation.
 *
 * src: (H_src, W_src) uint8 buffer.
 * dst: (H_dst, W_dst) uint8 output buffer.
 * H: (3x3) row-major forward homography matrix.
 * border_val: fill value for coordinates falling outside source boundary.
 */
void warp_perspective_bilinear_simd(
    const uint8_t* src, int32_t src_w, int32_t src_h,
    uint8_t* dst, int32_t dst_w, int32_t dst_h,
    const float H[9], uint8_t border_val = 114
) noexcept;

} // namespace stv::cv
