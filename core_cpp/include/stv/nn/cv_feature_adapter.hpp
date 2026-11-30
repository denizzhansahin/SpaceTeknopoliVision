// core_cpp/include/stv/nn/cv_feature_adapter.hpp
#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <array>

namespace stv::nn {

/**
 * @brief Normalized geometric shape descriptors for contour and mask conditioning.
 * Matches Roadmap Section 11.3:
 *   e_elongation = lambda_max / (lambda_min + eps)
 *   e_fill = A_mask / (A_hull + eps)
 *   e_compact = 4 * pi * A / (P^2 + eps)
 */
struct ShapeDescriptors {
    float elongation = 1.0f;  // Eigenvalue ratio
    float fill_ratio = 1.0f;  // Solidity: A_mask / A_hull
    float compactness = 1.0f; // Isoperimetric quotient: 4 * pi * A / P^2

    static ShapeDescriptors compute(
        float mask_area,
        float perimeter,
        float hull_area,
        float lambda_max,
        float lambda_min,
        float eps = 1e-6f
    ) noexcept {
        ShapeDescriptors desc;
        desc.elongation = lambda_max / std::max(lambda_min + eps, eps);
        desc.fill_ratio = std::clamp(mask_area / std::max(hull_area + eps, eps), 0.0f, 1.0f);
        const float p_sq = std::max(perimeter * perimeter, eps);
        desc.compactness = std::clamp(static_cast<float>(4.0 * M_PI) * mask_area / p_sq, 0.0f, 1.0f);
        return desc;
    }
};

/**
 * @brief Gated fusion configuration and forward pass for classic-CV and deep feature maps.
 * Matches Roadmap Section 11.2:
 *   G = sigmoid(W_g * [F || C] + b_g)
 *   F_fused = F + alpha * (G (*) (W_c * C))
 */
class CVFeatureAdapterKernel {
public:
    explicit CVFeatureAdapterKernel(float alpha = 0.0f) : alpha_(alpha) {}

    void set_alpha(float alpha) noexcept { alpha_ = alpha; }
    float get_alpha() const noexcept { return alpha_; }

    /**
     * @brief Performs element-wise gated fusion of deep feature tensor F and aligned CV map C.
     * When alpha == 0, F_fused is strictly equal to F (zero-init baseline identity preservation).
     */
    void fuse_elementwise(
        const float* __restrict f_in,
        const float* __restrict c_in,
        const float* __restrict gate,
        float* __restrict f_out,
        size_t total_elements
    ) const noexcept {
        if (!f_in || !f_out || total_elements == 0) return;

        if (std::abs(alpha_) < 1e-7f || !c_in || !gate) {
            // Identity passthrough
            std::copy(f_in, f_in + total_elements, f_out);
            return;
        }

        for (size_t i = 0; i < total_elements; ++i) {
            // F_fused = F + alpha * (gate * C)
            f_out[i] = f_in[i] + alpha_ * (gate[i] * c_in[i]);
        }
    }

    /**
     * @brief Computes elementwise sigmoid gate: g = 1 / (1 + exp(-x))
     */
    static void compute_sigmoid_gate(
        const float* __restrict src,
        float* __restrict dst,
        size_t count
    ) noexcept {
        if (!src || !dst) return;
        for (size_t i = 0; i < count; ++i) {
            float z = src[i];
            if (z > 20.0f) {
                dst[i] = 1.0f;
            } else if (z < -20.0f) {
                dst[i] = 0.0f;
            } else {
                dst[i] = 1.0f / (1.0f + std::exp(-z));
            }
        }
    }

private:
    float alpha_{0.0f};
};

} // namespace stv::nn
