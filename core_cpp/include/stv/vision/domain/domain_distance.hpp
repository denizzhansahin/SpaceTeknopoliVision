#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>

namespace stv::vision::domain {

/**
 * @brief Statistical discrepancy measures between source and target feature distributions.
 */
class DomainDistance {
public:
    /**
     * @brief Computes squared Euclidean distance between two vectors.
     */
    static inline float squared_distance(const float* a, const float* b, int32_t dim) noexcept {
        float sum = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            float d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }

    /**
     * @brief Computes Maximum Mean Discrepancy (MMD^2) with Gaussian RBF kernel.
     * 
     * @param xs Source features [ns * dim].
     * @param ns Number of source samples.
     * @param xt Target features [nt * dim].
     * @param nt Number of target samples.
     * @param dim Feature dimension.
     * @param gamma RBF kernel bandwidth gamma = 1 / (2 * sigma^2).
     * @return float MMD^2 value >= 0.
     */
    static float compute_mmd(
        const float* xs,
        int32_t ns,
        const float* xt,
        int32_t nt,
        int32_t dim,
        float gamma = 0.5f
    ) noexcept {
        if (!xs || !xt || ns <= 0 || nt <= 0 || dim <= 0) return 0.0f;

        // Sum over xs x xs
        double k_ss = 0.0;
        for (int32_t i = 0; i < ns; ++i) {
            for (int32_t j = 0; j < ns; ++j) {
                float sq_d = squared_distance(xs + (i * dim), xs + (j * dim), dim);
                k_ss += std::exp(-gamma * sq_d);
            }
        }
        k_ss /= (static_cast<double>(ns) * ns);

        // Sum over xt x xt
        double k_tt = 0.0;
        for (int32_t i = 0; i < nt; ++i) {
            for (int32_t j = 0; j < nt; ++j) {
                float sq_d = squared_distance(xt + (i * dim), xt + (j * dim), dim);
                k_tt += std::exp(-gamma * sq_d);
            }
        }
        k_tt /= (static_cast<double>(nt) * nt);

        // Cross sum over xs x xt
        double k_st = 0.0;
        for (int32_t i = 0; i < ns; ++i) {
            for (int32_t j = 0; j < nt; ++j) {
                float sq_d = squared_distance(xs + (i * dim), xt + (j * dim), dim);
                k_st += std::exp(-gamma * sq_d);
            }
        }
        k_st /= (static_cast<double>(ns) * nt);

        double mmd_sq = k_ss - 2.0 * k_st + k_tt;
        return static_cast<float>(std::max(0.0, mmd_sq));
    }

    /**
     * @brief Computes distance between source and target mean vectors.
     */
    static float compute_centroid_distance(
        const float* xs,
        int32_t ns,
        const float* xt,
        int32_t nt,
        int32_t dim
    ) noexcept {
        if (!xs || !xt || ns <= 0 || nt <= 0 || dim <= 0) return 0.0f;

        float sum_sq = 0.0f;
        for (int32_t d = 0; d < dim; ++d) {
            float mean_s = 0.0f;
            for (int32_t i = 0; i < ns; ++i) mean_s += xs[i * dim + d];
            mean_s /= static_cast<float>(ns);

            float mean_t = 0.0f;
            for (int32_t i = 0; i < nt; ++i) mean_t += xt[i * dim + d];
            mean_t /= static_cast<float>(nt);

            float diff = mean_s - mean_t;
            sum_sq += diff * diff;
        }
        return std::sqrt(sum_sq);
    }
};

} // namespace stv::vision::domain
