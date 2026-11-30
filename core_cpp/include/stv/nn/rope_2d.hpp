// core_cpp/include/stv/nn/rope_2d.hpp
#pragma once

#include <vector>
#include <cmath>
#include <cstdint>

namespace stv::nn {

/**
 * @brief C++20 Resolution-Independent 2D Rotary Position Embedding (2D-RoPE).
 * Applies X-frequencies to first half of head dimensions and Y-frequencies to second half.
 */
class RotaryEmbedding2D {
public:
    int64_t dim;
    int64_t dim_half;
    float base;

    explicit RotaryEmbedding2D(int64_t head_dim, float base_val = 10000.0f)
        : dim(head_dim), dim_half(head_dim / 2), base(base_val) {}

    /**
     * @brief Rotates a single head vector at spatial position (x, y).
     * @param vec In-out vector of size [dim]
     * @param x Horizontal pixel grid coordinate
     * @param y Vertical pixel grid coordinate
     */
    void rotate_vector(float* __restrict vec, float x, float y) const noexcept {
        const int64_t freq_dim = dim_half / 2;

        // 1. X-axis rotation on first half of channels [0 .. dim_half - 1]
        for (int64_t i = 0; i < freq_dim; ++i) {
            float theta = std::pow(base, -2.0f * static_cast<float>(i) / static_cast<float>(dim_half));
            float angle = x * theta;
            float cos_val = std::cos(angle);
            float sin_val = std::sin(angle);

            float v1 = vec[i * 2 + 0];
            float v2 = vec[i * 2 + 1];

            vec[i * 2 + 0] = v1 * cos_val - v2 * sin_val;
            vec[i * 2 + 1] = v1 * sin_val + v2 * cos_val;
        }

        // 2. Y-axis rotation on second half of channels [dim_half .. dim - 1]
        float* vec_y = vec + dim_half;
        for (int64_t i = 0; i < freq_dim; ++i) {
            float theta = std::pow(base, -2.0f * static_cast<float>(i) / static_cast<float>(dim_half));
            float angle = y * theta;
            float cos_val = std::cos(angle);
            float sin_val = std::sin(angle);

            float v1 = vec_y[i * 2 + 0];
            float v2 = vec_y[i * 2 + 1];

            vec_y[i * 2 + 0] = v1 * cos_val - v2 * sin_val;
            vec_y[i * 2 + 1] = v1 * sin_val + v2 * cos_val;
        }
    }
};

} // namespace stv::nn
