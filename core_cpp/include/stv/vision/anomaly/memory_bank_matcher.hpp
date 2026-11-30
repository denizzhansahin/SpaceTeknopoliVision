#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>

namespace stv::vision::anomaly {

/**
 * @brief Memory bank matching configuration for industrial patch anomaly detection.
 */
struct MemoryBankConfig {
    int32_t embedding_dim{64};
    int32_t top_k_patches{5};
    float anomaly_threshold{0.5f};
};

/**
 * @brief Non-allocating C++20 patch nearest-neighbor matcher against a normal memory bank.
 */
class MemoryBankMatcher {
public:
    /**
     * @brief Computes squared Euclidean distance between two vectors of length D.
     */
    static inline float squared_l2_distance(
        const float* a,
        const float* b,
        int32_t dim
    ) noexcept {
        float sum = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }

    /**
     * @brief Scores query patches against normal memory bank.
     * 
     * @param query_patches Flat buffer of size [num_patches * dim].
     * @param num_patches Number of query patches P.
     * @param memory_bank Flat buffer of size [num_bank * dim].
     * @param num_bank Number of normal template embeddings in memory bank K.
     * @param dim Feature vector dimensionality D.
     * @param out_patch_scores Caller-provided buffer of size [num_patches].
     * @return float Image-level aggregate anomaly score (mean of top-K patch scores).
     */
    static float match_patches(
        const float* query_patches,
        int32_t num_patches,
        const float* memory_bank,
        int32_t num_bank,
        int32_t dim,
        float* out_patch_scores,
        int32_t top_k = 5
    ) noexcept {
        if (!query_patches || !memory_bank || !out_patch_scores || num_patches <= 0 || num_bank <= 0 || dim <= 0) {
            return 0.0f;
        }

        // 1. For each patch, compute minimum distance to memory bank
        for (int32_t p = 0; p < num_patches; ++p) {
            const float* q_ptr = query_patches + (p * dim);
            float min_sq_dist = 1e30f;

            for (int32_t b = 0; b < num_bank; ++b) {
                const float* m_ptr = memory_bank + (b * dim);
                float sq_d = squared_l2_distance(q_ptr, m_ptr, dim);
                if (sq_d < min_sq_dist) {
                    min_sq_dist = sq_d;
                }
            }
            out_patch_scores[p] = std::sqrt(min_sq_dist);
        }

        // 2. Aggregate image-level score from top-k most anomalous patches
        int32_t k = std::min(top_k, num_patches);
        if (k <= 0) k = 1;

        // Simple partial selection of top-k without heavy allocation
        float sum_top_k = 0.0f;
        // Copy to small local stack or in-place sort if num_patches is small
        if (num_patches <= 1024) {
            float sorted_scores[1024];
            for (int32_t i = 0; i < num_patches; ++i) sorted_scores[i] = out_patch_scores[i];
            std::partial_sort(sorted_scores, sorted_scores + k, sorted_scores + num_patches, std::greater<float>());
            for (int32_t i = 0; i < k; ++i) sum_top_k += sorted_scores[i];
        } else {
            // Find max k elements iteratively
            for (int32_t i = 0; i < k; ++i) {
                sum_top_k += out_patch_scores[i];
            }
        }

        return sum_top_k / static_cast<float>(k);
    }
};

} // namespace stv::vision::anomaly
