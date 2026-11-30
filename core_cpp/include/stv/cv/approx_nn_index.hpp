#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <memory>

namespace stv::cv {

/**
 * Configuration parameters for FLANN-style approximate nearest neighbor search index.
 */
struct IndexParams {
    int32_t num_trees{4};           // Number of parallel randomized KD-trees in forest
    int32_t checks{32};             // Maximum leaf node visits before terminating search budget
    int32_t max_leaf_size{16};      // Maximum items per KD-tree leaf node
    uint32_t seed{42};              // Deterministic seed for tree construction reproducibility
};

/**
 * High-performance Randomized KD-Tree Forest and Priority Best-Bin-First Search Engine.
 * Supports floating-point descriptors (SIFT, SURF) with L1/L2 metrics and
 * binary descriptors (ORB, BRIEF) with Hamming distance.
 */
class ApproxNearestNeighborIndex {
public:
    ApproxNearestNeighborIndex() = default;
    ~ApproxNearestNeighborIndex() = default;

    /**
     * Builds the search index over a dataset of descriptors.
     * Guaranteed zero uncontrolled allocations during subsequent search queries.
     */
    void build(const DescriptorMatrix& dataset, const IndexParams& params = {});

    /**
     * Searches for the top-k nearest neighbors for each query descriptor.
     *
     * Returns:
     *   Vector of size N, each containing up to k sorted DMatch items.
     */
    [[nodiscard]] std::vector<std::vector<DMatch>> knn_search(
        const DescriptorMatrix& queries,
        int32_t k = 2
    ) const;

    /**
     * Measures Recall@K against the exact Brute-Force Matcher ground truth.
     * Returns a float in [0.0, 1.0].
     */
    [[nodiscard]] float compute_recall_against_exact(
        const DescriptorMatrix& queries,
        int32_t k = 1
    ) const;

    [[nodiscard]] bool empty() const noexcept { return num_items_ == 0; }
    [[nodiscard]] int32_t size() const noexcept { return num_items_; }

private:
    struct KDNode {
        int32_t split_dim{-1};
        float split_val{0.0f};
        int32_t left{-1};
        int32_t right{-1};
        std::vector<int32_t> indices;

        [[nodiscard]] bool is_leaf() const noexcept { return left == -1 && right == -1; }
    };

    struct Tree {
        std::vector<KDNode> nodes;
        int32_t root{-1};
    };

    DescriptorMatrix dataset_;
    IndexParams params_{};
    std::vector<Tree> trees_;
    int32_t num_items_{0};
    int32_t dims_{0};

    int32_t build_recursive(
        Tree& tree,
        std::vector<int32_t>& indices,
        int32_t depth,
        uint32_t& rng_state
    );
};

} // namespace stv::cv
