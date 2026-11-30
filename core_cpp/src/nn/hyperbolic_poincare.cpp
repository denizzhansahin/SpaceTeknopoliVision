#include "stv/nn/hyperbolic_poincare.hpp"
#include <algorithm>
#include <cmath>

namespace stv::nn {

PoincareManifoldEngine::PoincareManifoldEngine(float curvature)
    : c_(std::max(curvature, 1e-4f)) {}

void PoincareManifoldEngine::project_to_ball(float* x, size_t dim, float eps) const noexcept {
    if (!x || dim == 0) return;
    float norm_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) norm_sq += x[i] * x[i];
    float max_norm = (1.0f - eps) / std::sqrt(c_);
    float norm = std::sqrt(norm_sq);
    if (norm > max_norm) {
        float scale = max_norm / std::max(norm, 1e-8f);
        for (size_t i = 0; i < dim; ++i) x[i] *= scale;
    }
}

void PoincareManifoldEngine::mobius_add(
    const float* u,
    const float* v,
    float* out,
    size_t dim
) const noexcept {
    if (!u || !v || !out || dim == 0) return;

    float u2 = 0.0f, v2 = 0.0f, uv = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        u2 += u[i] * u[i];
        v2 += v[i] * v[i];
        uv += u[i] * v[i];
    }

    float denom = 1.0f + 2.0f * c_ * uv + c_ * c_ * u2 * v2;
    denom = std::max(denom, 1e-7f);

    float alpha = 1.0f + 2.0f * c_ * uv + c_ * v2;
    float beta = 1.0f - c_ * u2;

    for (size_t i = 0; i < dim; ++i) {
        out[i] = (alpha * u[i] + beta * v[i]) / denom;
    }
}

float PoincareManifoldEngine::compute_geodesic_distance(
    const float* u,
    const float* v,
    size_t dim
) const noexcept {
    if (!u || !v || dim == 0) return 0.0f;

    // Compute -u
    std::vector<float> neg_u(dim);
    for (size_t i = 0; i < dim; ++i) neg_u[i] = -u[i];

    std::vector<float> diff(dim);
    mobius_add(neg_u.data(), v, diff.data(), dim);

    float norm_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) norm_sq += diff[i] * diff[i];
    float norm = std::sqrt(norm_sq);

    float sqrt_c = std::sqrt(c_);
    float arg = std::clamp(sqrt_c * norm, 0.0f, 1.0f - 1e-6f);
    return (2.0f / sqrt_c) * std::atanh(arg);
}

void PoincareManifoldEngine::exp_map_zero(
    const float* v_tangent,
    float* out_poincare,
    size_t dim
) const noexcept {
    if (!v_tangent || !out_poincare || dim == 0) return;

    float norm_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) norm_sq += v_tangent[i] * v_tangent[i];
    float norm = std::sqrt(norm_sq);

    if (norm < 1e-8f) {
        for (size_t i = 0; i < dim; ++i) out_poincare[i] = 0.0f;
        return;
    }

    float sqrt_c = std::sqrt(c_);
    float scale = std::tanh(sqrt_c * norm) / (sqrt_c * norm);
    for (size_t i = 0; i < dim; ++i) {
        out_poincare[i] = scale * v_tangent[i];
    }
}

void PoincareManifoldEngine::log_map_zero(
    const float* y_poincare,
    float* out_tangent,
    size_t dim
) const noexcept {
    if (!y_poincare || !out_tangent || dim == 0) return;

    float norm_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) norm_sq += y_poincare[i] * y_poincare[i];
    float norm = std::sqrt(norm_sq);

    if (norm < 1e-8f) {
        for (size_t i = 0; i < dim; ++i) out_tangent[i] = 0.0f;
        return;
    }

    float sqrt_c = std::sqrt(c_);
    float arg = std::clamp(sqrt_c * norm, 0.0f, 1.0f - 1e-6f);
    float scale = std::atanh(arg) / (sqrt_c * norm);
    for (size_t i = 0; i < dim; ++i) {
        out_tangent[i] = scale * y_poincare[i];
    }
}

} // namespace stv::nn
