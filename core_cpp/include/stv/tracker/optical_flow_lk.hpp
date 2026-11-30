// core_cpp/include/stv/tracker/optical_flow_lk.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

namespace stv::tracker {

struct FlowVector2D {
    float vx = 0.0f;
    float vy = 0.0f;
    bool valid = false;
};

/**
 * @brief C++20 Lucas-Kanade Structure Tensor Sparse Optical Flow & Frame-Skipping Engine.
 * 
 * Enables 3x FPS inference acceleration by propagating bounding boxes and segmentation
 * polygons across intermediate skipped frames without executing deep neural network backbones.
 */
class SparseOpticalFlowLK {
public:
    /**
     * @brief Computes 2D optical flow displacement (vx, vy) for a specific point (px, py)
     *        using the local (2*win_r + 1)^2 structure tensor G * v = b.
     */
    static FlowVector2D compute_point_flow(
        const float* __restrict prev_gray,
        const float* __restrict curr_gray,
        int32_t width,
        int32_t height,
        float px,
        float py,
        int32_t win_radius = 4,
        int32_t num_iters = 3
    ) noexcept;

    /**
     * @brief Estimates Camera Motion Compensation (CMC) ego-motion vector via grid median filtering.
     */
    static FlowVector2D estimate_camera_ego_motion(
        const float* __restrict prev_gray,
        const float* __restrict curr_gray,
        int32_t width,
        int32_t height,
        int32_t grid_cols = 8,
        int32_t grid_rows = 6
    ) noexcept;

    /**
     * @brief Propagates box center in-place using optical flow with Kalman velocity fallback.
     */
    static void propagate_box(
        const float* __restrict prev_gray,
        const float* __restrict curr_gray,
        int32_t width,
        int32_t height,
        float& inout_xc,
        float& inout_yc,
        float fallback_vx,
        float fallback_vy
    ) noexcept;

    /**
     * @brief Propagates segmentation polygon vertices in-place using optical flow.
     */
    static void propagate_polygon(
        const float* __restrict prev_gray,
        const float* __restrict curr_gray,
        int32_t width,
        int32_t height,
        float* inout_poly_xy,
        size_t num_vertices,
        float fallback_vx,
        float fallback_vy
    ) noexcept;
};

} // namespace stv::tracker
