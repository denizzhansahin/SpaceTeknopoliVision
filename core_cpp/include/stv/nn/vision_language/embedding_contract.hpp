#pragma once

#include <cstddef>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <span>

namespace stv::nn::vision_language {

/**
 * @brief Zero-heap borrowed view of a dense representation embedding vector.
 */
struct EmbeddingView {
    const float* data{nullptr};
    size_t dimension{0};
    bool normalized{false};

    constexpr EmbeddingView() = default;
    constexpr EmbeddingView(const float* ptr, size_t dim, bool is_norm = false)
        : data(ptr), dimension(dim), normalized(is_norm) {}

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return data != nullptr && dimension > 0;
    }

    [[nodiscard]] std::span<const float> as_span() const noexcept {
        return (data && dimension > 0) ? std::span<const float>(data, dimension) : std::span<const float>{};
    }
};

/**
 * @brief Computes Euclidean (L2) norm of a vector.
 */
inline float l2_norm(const float* vec, size_t dim) noexcept {
    if (!vec || dim == 0) return 0.0f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
    }
    return static_cast<float>(std::sqrt(sum_sq));
}

/**
 * @brief Computes dot product between two float vectors.
 */
inline float dot_product(const float* a, const float* b, size_t dim) noexcept {
    if (!a || !b || dim == 0) return 0.0f;
    double dot = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dot);
}

/**
 * @brief Computes cosine similarity between two vectors.
 * If vectors are pre-normalized, performs fast dot product.
 */
inline float cosine_similarity(const float* a, const float* b, size_t dim,
                              bool a_norm = false, bool b_norm = false,
                              float eps = 1e-8f) noexcept {
    if (!a || !b || dim == 0) return 0.0f;
    float dot = dot_product(a, b, dim);
    if (a_norm && b_norm) {
        return std::clamp(dot, -1.0f, 1.0f);
    }
    float norm_a = a_norm ? 1.0f : l2_norm(a, dim);
    float norm_b = b_norm ? 1.0f : l2_norm(b, dim);
    float denom = std::max(norm_a * norm_b, eps);
    return std::clamp(dot / denom, -1.0f, 1.0f);
}

} // namespace stv::nn::vision_language
