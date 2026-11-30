// core_cpp/src/tracker/optical_flow_lk.cpp
#include "stv/tracker/optical_flow_lk.hpp"

namespace stv::tracker {

FlowVector2D SparseOpticalFlowLK::compute_point_flow(
    const float* __restrict prev_gray,
    const float* __restrict curr_gray,
    int32_t width,
    int32_t height,
    float px,
    float py,
    int32_t win_radius,
    int32_t num_iters
) noexcept {
    FlowVector2D flow{0.0f, 0.0f, false};
    if (prev_gray == nullptr || curr_gray == nullptr) return flow;

    const int32_t cx = static_cast<int32_t>(std::round(px));
    const int32_t cy = static_cast<int32_t>(std::round(py));

    if (cx - win_radius - 1 < 0 || cx + win_radius + 1 >= width ||
        cy - win_radius - 1 < 0 || cy + win_radius + 1 >= height) {
        return flow;
    }

    // 1. Structure Tensor G on fixed prev_gray template
    float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;
    for (int32_t dy = -win_radius; dy <= win_radius; ++dy) {
        const int32_t y = cy + dy;
        for (int32_t dx = -win_radius; dx <= win_radius; ++dx) {
            const int32_t x = cx + dx;
            const float ix = 0.5f * (prev_gray[y * width + (x + 1)] - prev_gray[y * width + (x - 1)]);
            const float iy = 0.5f * (prev_gray[(y + 1) * width + x] - prev_gray[(y - 1) * width + x]);
            gxx += ix * ix;
            gxy += ix * iy;
            gyy += iy * iy;
        }
    }

    // Shi-Tomasi eigenvalue and determinant stability check
    const float det = gxx * gyy - gxy * gxy;
    const float trace = gxx + gyy;
    const float min_eig = 0.5f * (trace - std::sqrt(std::max(0.0f, trace * trace - 4.0f * det)));
    if (det < 1e-5f || min_eig < 1e-4f) {
        return flow;
    }
    const float inv_det = 1.0f / det;

    // 2. Iterative Gauss-Newton Lucas-Kanade refinement
    float vx = 0.0f, vy = 0.0f;
    for (int32_t iter = 0; iter < num_iters; ++iter) {
        float bx = 0.0f, by = 0.0f;

        for (int32_t dy = -win_radius; dy <= win_radius; ++dy) {
            const int32_t y = cy + dy;
            const float ty = static_cast<float>(y) + vy;
            const int32_t ty0 = std::clamp(static_cast<int32_t>(std::floor(ty)), 0, height - 2);
            const float fy = ty - static_cast<float>(ty0);

            for (int32_t dx = -win_radius; dx <= win_radius; ++dx) {
                const int32_t x = cx + dx;
                const float tx = static_cast<float>(x) + vx;
                const int32_t tx0 = std::clamp(static_cast<int32_t>(std::floor(tx)), 0, width - 2);
                const float fx = tx - static_cast<float>(tx0);

                // Subpixel bilinear interpolation on curr_gray
                const float c00 = curr_gray[ty0 * width + tx0];
                const float c10 = curr_gray[ty0 * width + (tx0 + 1)];
                const float c01 = curr_gray[(ty0 + 1) * width + tx0];
                const float c11 = curr_gray[(ty0 + 1) * width + (tx0 + 1)];
                const float i_curr = (1.0f - fy) * ((1.0f - fx) * c00 + fx * c10)
                                   + fy * ((1.0f - fx) * c01 + fx * c11);

                const float it = i_curr - prev_gray[y * width + x];
                const float ix = 0.5f * (prev_gray[y * width + (x + 1)] - prev_gray[y * width + (x - 1)]);
                const float iy = 0.5f * (prev_gray[(y + 1) * width + x] - prev_gray[(y - 1) * width + x]);

                bx -= ix * it;
                by -= iy * it;
            }
        }

        // Cramer rule: dv = G^-1 * b
        const float dvx = (gyy * bx - gxy * by) * inv_det;
        const float dvy = (gxx * by - gxy * bx) * inv_det;
        vx += dvx;
        vy += dvy;

        if (dvx * dvx + dvy * dvy < 1e-4f) break;
    }

    flow.vx = vx;
    flow.vy = vy;
    flow.valid = true;
    return flow;
}

FlowVector2D SparseOpticalFlowLK::estimate_camera_ego_motion(
    const float* __restrict prev_gray,
    const float* __restrict curr_gray,
    int32_t width,
    int32_t height,
    int32_t grid_cols,
    int32_t grid_rows
) noexcept {
    if (prev_gray == nullptr || curr_gray == nullptr || width <= 0 || height <= 0) {
        return FlowVector2D{0.0f, 0.0f, false};
    }

    std::vector<float> vx_list, vy_list;
    vx_list.reserve(grid_cols * grid_rows);
    vy_list.reserve(grid_cols * grid_rows);

    const int32_t step_x = width / (grid_cols + 1);
    const int32_t step_y = height / (grid_rows + 1);

    for (int32_t r = 1; r <= grid_rows; ++r) {
        for (int32_t c = 1; c <= grid_cols; ++c) {
            auto f = compute_point_flow(
                prev_gray, curr_gray, width, height,
                static_cast<float>(c * step_x),
                static_cast<float>(r * step_y)
            );
            if (f.valid) {
                vx_list.push_back(f.vx);
                vy_list.push_back(f.vy);
            }
        }
    }

    if (vx_list.empty()) return FlowVector2D{0.0f, 0.0f, false};

    size_t mid = vx_list.size() / 2;
    std::nth_element(vx_list.begin(), vx_list.begin() + mid, vx_list.end());
    std::nth_element(vy_list.begin(), vy_list.begin() + mid, vy_list.end());
    return FlowVector2D{vx_list[mid], vy_list[mid], true};
}

void SparseOpticalFlowLK::propagate_box(
    const float* __restrict prev_gray,
    const float* __restrict curr_gray,
    int32_t width,
    int32_t height,
    float& inout_xc,
    float& inout_yc,
    float fallback_vx,
    float fallback_vy
) noexcept {
    auto f = compute_point_flow(prev_gray, curr_gray, width, height, inout_xc, inout_yc);
    if (f.valid) {
        inout_xc += f.vx;
        inout_yc += f.vy;
    } else {
        inout_xc += fallback_vx;
        inout_yc += fallback_vy;
    }
}

void SparseOpticalFlowLK::propagate_polygon(
    const float* __restrict prev_gray,
    const float* __restrict curr_gray,
    int32_t width,
    int32_t height,
    float* inout_poly_xy,
    size_t num_vertices,
    float fallback_vx,
    float fallback_vy
) noexcept {
    if (inout_poly_xy == nullptr || num_vertices == 0) return;

    for (size_t i = 0; i < num_vertices; ++i) {
        const float px = inout_poly_xy[i * 2 + 0];
        const float py = inout_poly_xy[i * 2 + 1];

        auto f = compute_point_flow(prev_gray, curr_gray, width, height, px, py);
        if (f.valid) {
            inout_poly_xy[i * 2 + 0] += f.vx;
            inout_poly_xy[i * 2 + 1] += f.vy;
        } else {
            inout_poly_xy[i * 2 + 0] += fallback_vx;
            inout_poly_xy[i * 2 + 1] += fallback_vy;
        }
    }
}

} // namespace stv::tracker
