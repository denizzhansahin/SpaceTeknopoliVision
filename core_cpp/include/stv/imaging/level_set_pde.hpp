#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cmath>

namespace stv::imaging {

struct LevelSetConfig {
    float time_step = 0.1f;         // CFL stability criterion dt <= 0.25 * dx^2
    float balloon_force = 0.2f;     // Balloon inflation coefficient nu
    float curvature_weight = 1.0f;  // Mean curvature smoothing weight
    int max_iterations = 30;        // Maximum PDE time evolution steps
    float convergence_eps = 1e-4f;  // Early stopping delta phi
};

class LevelSetPDESolver {
public:
    explicit LevelSetPDESolver(const LevelSetConfig& config = LevelSetConfig{});
    ~LevelSetPDESolver() = default;

    // Edge stopping function g(I) = 1 / (1 + |grad(G * I)|^2)
    void compute_edge_stopping_function(
        const float* image_grayscale,
        float* g_out,
        size_t height,
        size_t width
    ) const noexcept;

    // Initialize Signed Distance Function (SDF) from binary mask: inside = -2.0, outside = +2.0
    void initialize_sdf_from_mask(
        const uint8_t* binary_mask,
        float* phi_sdf,
        size_t height,
        size_t width
    ) const noexcept;

    // Geodesic Active Contour PDE Evolution
    void evolve_contour(
        float* phi_sdf,
        const float* g_edge,
        size_t height,
        size_t width
    ) const noexcept;

    // Extract zero-level set binary mask: phi <= 0.0
    void extract_refined_mask(
        const float* phi_sdf,
        uint8_t* out_mask,
        size_t height,
        size_t width
    ) const noexcept;

private:
    LevelSetConfig cfg_;
};

} // namespace stv::imaging
