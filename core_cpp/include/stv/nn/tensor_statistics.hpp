#pragma once

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <limits>

namespace stv::nn {

/**
 * @brief Summary statistics of a tensor buffer.
 */
struct TensorStatistics {
    size_t num_elements{0};
    float min_val{0.0f};
    float max_val{0.0f};
    float mean{0.0f};
    float variance{0.0f};
    float std_dev{0.0f};
    float sparsity{0.0f}; // Fraction of values equal to 0 (or within eps)
    size_t nan_count{0};
    size_t inf_count{0};

    [[nodiscard]] bool is_finite() const noexcept {
        return nan_count == 0 && inf_count == 0;
    }
};

/**
 * @brief Computes zero-heap summary statistics over a float buffer.
 * Uses Welford's algorithm or two-pass for numerical stability.
 */
inline TensorStatistics compute_tensor_statistics(const float* data, size_t n, float zero_threshold = 1e-7f) noexcept {
    TensorStatistics stats{};
    if (!data || n == 0) {
        return stats;
    }

    stats.num_elements = n;
    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    size_t zero_count = 0;
    size_t nan_c = 0;
    size_t inf_c = 0;

    for (size_t i = 0; i < n; ++i) {
        const float val = data[i];
        if (std::isnan(val)) {
            nan_c++;
            continue;
        }
        if (std::isinf(val)) {
            inf_c++;
            continue;
        }

        if (val < min_v) min_v = val;
        if (val > max_v) max_v = val;
        sum += static_cast<double>(val);

        if (std::abs(val) <= zero_threshold) {
            zero_count++;
        }
    }

    stats.nan_count = nan_c;
    stats.inf_count = inf_c;
    stats.sparsity = static_cast<float>(zero_count) / static_cast<float>(n);

    const size_t valid_count = n - nan_c - inf_c;
    if (valid_count == 0) {
        stats.min_val = 0.0f;
        stats.max_val = 0.0f;
        stats.mean = 0.0f;
        stats.variance = 0.0f;
        stats.std_dev = 0.0f;
        return stats;
    }

    stats.min_val = min_v;
    stats.max_val = max_v;
    const double mean_d = sum / static_cast<double>(valid_count);
    stats.mean = static_cast<float>(mean_d);

    // Second pass for variance
    double var_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float val = data[i];
        if (!std::isnan(val) && !std::isinf(val)) {
            const double diff = static_cast<double>(val) - mean_d;
            var_sum += diff * diff;
        }
    }

    const double var_d = (valid_count > 1) ? (var_sum / static_cast<double>(valid_count)) : 0.0;
    stats.variance = static_cast<float>(var_d);
    stats.std_dev = std::sqrt(stats.variance);

    return stats;
}

} // namespace stv::nn
