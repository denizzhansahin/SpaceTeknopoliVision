#include "stv/imaging/level_set_pde.hpp"
#include <algorithm>
#include <cmath>

namespace stv::imaging {

LevelSetPDESolver::LevelSetPDESolver(const LevelSetConfig& config)
    : cfg_(config) {}

void LevelSetPDESolver::compute_edge_stopping_function(
    const float* image_grayscale,
    float* g_out,
    size_t height,
    size_t width
) const noexcept {
    if (!image_grayscale || !g_out || height < 3 || width < 3) return;

    for (size_t y = 1; y < height - 1; ++y) {
        for (size_t x = 1; x < width - 1; ++x) {
            float dx = 0.5f * (image_grayscale[y * width + (x + 1)] - image_grayscale[y * width + (x - 1)]);
            float dy = 0.5f * (image_grayscale[(y + 1) * width + x] - image_grayscale[(y - 1) * width + x]);
            float grad_sqr = dx * dx + dy * dy;
            g_out[y * width + x] = 1.0f / (1.0f + grad_sqr);
        }
    }
    // Boundary replication
    for (size_t x = 0; x < width; ++x) {
        g_out[x] = g_out[width + x];
        g_out[(height - 1) * width + x] = g_out[(height - 2) * width + x];
    }
    for (size_t y = 0; y < height; ++y) {
        g_out[y * width] = g_out[y * width + 1];
        g_out[y * width + (width - 1)] = g_out[y * width + (width - 2)];
    }
}

void LevelSetPDESolver::initialize_sdf_from_mask(
    const uint8_t* binary_mask,
    float* phi_sdf,
    size_t height,
    size_t width
) const noexcept {
    if (!binary_mask || !phi_sdf) return;

    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            phi_sdf[y * width + x] = binary_mask[y * width + x] ? -2.0f : 2.0f;
        }
    }
}

void LevelSetPDESolver::evolve_contour(
    float* phi_sdf,
    const float* g_edge,
    size_t height,
    size_t width
) const noexcept {
    if (!phi_sdf || !g_edge || height < 3 || width < 3) return;

    std::vector<float> dphi(height * width, 0.0f);

    for (int iter = 0; iter < cfg_.max_iterations; ++iter) {
        for (size_t y = 1; y < height - 1; ++y) {
            for (size_t x = 1; x < width - 1; ++x) {
                size_t idx = y * width + x;
                float p = phi_sdf[idx];
                float px = 0.5f * (phi_sdf[idx + 1] - phi_sdf[idx - 1]);
                float py = 0.5f * (phi_sdf[idx + width] - phi_sdf[idx - width]);
                float pxx = phi_sdf[idx + 1] - 2.0f * p + phi_sdf[idx - 1];
                float pyy = phi_sdf[idx + width] - 2.0f * p + phi_sdf[idx - width];
                float pxy = 0.25f * (phi_sdf[idx + width + 1] - phi_sdf[idx + width - 1] -
                                     phi_sdf[idx - width + 1] + phi_sdf[idx - width - 1]);

                float grad_norm = std::sqrt(px * px + py * py + 1e-8f);
                float kappa = (pxx * py * py - 2.0f * px * py * pxy + pyy * px * px) /
                              std::max(std::pow(grad_norm, 3.0f), 1e-6f);

                float g = g_edge[idx];
                float gx = 0.5f * (g_edge[idx + 1] - g_edge[idx - 1]);
                float gy = 0.5f * (g_edge[idx + width] - g_edge[idx - width]);

                // Level-set flow: dphi/dt = g * (kappa + nu) * |grad_phi| + (gx * px + gy * py)
                float flow = g * (cfg_.curvature_weight * kappa + cfg_.balloon_force) * grad_norm +
                             (gx * px + gy * py);

                dphi[idx] = flow;
            }
        }

        for (size_t i = 0; i < height * width; ++i) {
            phi_sdf[i] += cfg_.time_step * dphi[i];
        }
    }
}

void LevelSetPDESolver::extract_refined_mask(
    const float* phi_sdf,
    uint8_t* out_mask,
    size_t height,
    size_t width
) const noexcept {
    if (!phi_sdf || !out_mask) return;
    for (size_t i = 0; i < height * width; ++i) {
        out_mask[i] = (phi_sdf[i] <= 0.0f) ? 1 : 0;
    }
}

} // namespace stv::imaging
