#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for Brute-Force feature matcher.
 */
struct MatcherParams {
    DescriptorMetric metric{DescriptorMetric::HAMMING}; // Distance metric (HAMMING, L1, L2)
    int32_t k{2};                                       // Nearest neighbors to find per query
    float ratio_threshold{0.8f};                       // Lowe ratio threshold d1 / d2 (0.0f = disabled)
    bool cross_check{false};                            // Mutual best match requirement (q -> t && t -> q)
    float max_distance{1e9f};                           // Maximum allowable distance cutoff
};

/**
 * Performs brute-force descriptor matching with Lowe's ratio test and/or mutual cross-check.
 * Guaranteed O(k) working memory overhead per query — never allocates an O(N*M) dense distance matrix.
 *
 * Parameters:
 *   query: DescriptorMatrix containing query features (size N).
 *   train: DescriptorMatrix containing candidate train features (size M).
 *   params: Metric, ratio threshold, and cross-check flags.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   Filtered vector of verified DMatch pairs.
 */
std::vector<DMatch> match_descriptors(
    const DescriptorMatrix& query,
    const DescriptorMatrix& train,
    const MatcherParams& params = {},
    ScratchArena* scratch = nullptr
);

/**
 * Returns the top-k nearest neighbor matches for each query descriptor.
 *
 * Parameters:
 *   query: Query descriptors (N rows).
 *   train: Training descriptors (M rows).
 *   k: Number of nearest neighbors to retrieve (default 2).
 *   metric: Distance metric to apply.
 *   scratch: Optional linear scratch arena.
 *
 * Returns:
 *   Vector of size N, where each element contains up to k sorted DMatch items.
 */
std::vector<std::vector<DMatch>> match_knn(
    const DescriptorMatrix& query,
    const DescriptorMatrix& train,
    int32_t k = 2,
    DescriptorMetric metric = DescriptorMetric::HAMMING,
    ScratchArena* scratch = nullptr
);

} // namespace stv::cv
