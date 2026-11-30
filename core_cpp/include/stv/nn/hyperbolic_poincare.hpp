#pragma once

#include <cstddef>
#include <vector>
#include <cmath>

namespace stv::nn {

class PoincareManifoldEngine {
public:
    explicit PoincareManifoldEngine(float curvature = 1.0f);
    ~PoincareManifoldEngine() = default;

    // Project vector to Poincare open ball: ||x|| < (1 - eps) / sqrt(c)
    void project_to_ball(float* x, size_t dim, float eps = 1e-5f) const noexcept;

    // Mobius vector addition: out = u ⊕_c v
    void mobius_add(
        const float* u,
        const float* v,
        float* out,
        size_t dim
    ) const noexcept;

    // Poincare geodesic distance: d_B(u, v) = 2/sqrt(c) * artanh(sqrt(c) * ||-u ⊕_c v||)
    float compute_geodesic_distance(
        const float* u,
        const float* v,
        size_t dim
    ) const noexcept;

    // Exponential map from tangent space at origin to Poincare ball: Exp_0(v)
    void exp_map_zero(
        const float* v_tangent,
        float* out_poincare,
        size_t dim
    ) const noexcept;

    // Logarithmic map from Poincare ball to tangent space at origin: Log_0(y)
    void log_map_zero(
        const float* y_poincare,
        float* out_tangent,
        size_t dim
    ) const noexcept;

    float curvature() const noexcept { return c_; }

private:
    float c_; // Curvature parameter c > 0
};

} // namespace stv::nn
