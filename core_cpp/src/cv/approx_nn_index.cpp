#include "stv/cv/approx_nn_index.hpp"
#include "stv/cv/bf_matcher.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>
#include <vector>

namespace stv::cv {

namespace {

// Deterministic 32-bit linear congruential generator (LCG)
inline uint32_t next_lcg(uint32_t& state) noexcept {
    state = state * 1664525u + 1013904223u;
    return state;
}

// Distance helper
inline float calc_dist(
    const DescriptorMatrix& dataset, int32_t item_idx,
    const DescriptorMatrix& queries, int32_t query_idx
) noexcept {
    const int32_t cols = dataset.cols;

    if (dataset.type == DescriptorType::FLOAT_32) {
        const float* d = dataset.row_f32(item_idx);
        const float* q = queries.row_f32(query_idx);
        float sum_sq = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            const float diff = d[c] - q[c];
            sum_sq += diff * diff;
        }
        return std::sqrt(sum_sq);
    } else {
        const uint8_t* d = dataset.row_u8(item_idx);
        const uint8_t* q = queries.row_u8(query_idx);
        int32_t dist = 0;
        int32_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            uint64_t v_d, v_q;
            std::memcpy(&v_d, d + c, sizeof(uint64_t));
            std::memcpy(&v_q, q + c, sizeof(uint64_t));
            dist += __builtin_popcountll(v_d ^ v_q);
        }
        for (; c < cols; ++c) {
            dist += __builtin_popcount(static_cast<uint32_t>(d[c] ^ q[c]));
        }
        return static_cast<float>(dist);
    }
}

inline float get_dim_val(const DescriptorMatrix& matrix, int32_t row, int32_t dim) noexcept {
    if (matrix.type == DescriptorType::FLOAT_32) {
        return matrix.row_f32(row)[dim];
    } else {
        const int32_t byte_idx = dim / 8;
        const int32_t bit_idx = dim % 8;
        return ((matrix.row_u8(row)[byte_idx] >> bit_idx) & 1) ? 1.0f : 0.0f;
    }
}

} // anonymous namespace

void ApproxNearestNeighborIndex::build(const DescriptorMatrix& dataset, const IndexParams& params) {
    dataset_ = dataset;
    params_ = params;
    num_items_ = dataset.rows;
    dims_ = (dataset.type == DescriptorType::FLOAT_32) ? dataset.cols : (dataset.cols * 8);

    if (num_items_ <= 0 || dims_ <= 0) {
        trees_.clear();
        return;
    }

    const int32_t num_trees = std::clamp(params.num_trees, 1, 16);
    trees_.resize(num_trees);

    for (int32_t t = 0; t < num_trees; ++t) {
        uint32_t rng = params.seed + static_cast<uint32_t>(t * 7919);
        std::vector<int32_t> indices(num_items_);
        for (int32_t i = 0; i < num_items_; ++i) indices[i] = i;

        trees_[t].nodes.clear();
        trees_[t].nodes.reserve(static_cast<size_t>(num_items_) * 2);
        trees_[t].root = build_recursive(trees_[t], indices, 0, rng);
    }
}

int32_t ApproxNearestNeighborIndex::build_recursive(
    Tree& tree,
    std::vector<int32_t>& indices,
    int32_t depth,
    uint32_t& rng_state
) {
    const int32_t count = static_cast<int32_t>(indices.size());
    const int32_t node_idx = static_cast<int32_t>(tree.nodes.size());
    tree.nodes.emplace_back();

    if (count <= params_.max_leaf_size || depth >= 32) {
        tree.nodes[node_idx].indices = indices;
        return node_idx;
    }

    // Step 1: Select top candidate dimensions with highest variance
    struct DimVar {
        int32_t dim;
        float var;
    };
    std::vector<DimVar> sample_vars;
    const int32_t test_dims = std::min(dims_, 16);

    for (int32_t step = 0; step < test_dims; ++step) {
        const int32_t d = static_cast<int32_t>(next_lcg(rng_state) % static_cast<uint32_t>(dims_));
        float sum = 0.0f;
        float sum_sq = 0.0f;

        for (int32_t idx : indices) {
            const float val = get_dim_val(dataset_, idx, d);
            sum += val;
            sum_sq += val * val;
        }

        const float inv_n = 1.0f / static_cast<float>(count);
        const float mean = sum * inv_n;
        const float var = (sum_sq * inv_n) - (mean * mean);
        sample_vars.push_back({d, var});
    }

    std::sort(sample_vars.begin(), sample_vars.end(), [](const DimVar& a, const DimVar& b) {
        return a.var > b.var;
    });

    // Pick randomly among top 5 highest variance dimensions
    const int32_t top_pool = std::min(5, static_cast<int32_t>(sample_vars.size()));
    const int32_t pick_idx = static_cast<int32_t>(next_lcg(rng_state) % static_cast<uint32_t>(top_pool));
    const int32_t split_dim = sample_vars[pick_idx].dim;

    // Split value: mean along selected dimension
    float sum_d = 0.0f;
    for (int32_t idx : indices) {
        sum_d += get_dim_val(dataset_, idx, split_dim);
    }
    const float split_val = sum_d / static_cast<float>(count);

    // Partition indices into left and right
    std::vector<int32_t> left_idx;
    std::vector<int32_t> right_idx;
    left_idx.reserve(count / 2 + 1);
    right_idx.reserve(count / 2 + 1);

    for (int32_t idx : indices) {
        if (get_dim_val(dataset_, idx, split_dim) <= split_val) {
            left_idx.push_back(idx);
        } else {
            right_idx.push_back(idx);
        }
    }

    // Degenerate partition fallback
    if (left_idx.empty() || right_idx.empty()) {
        tree.nodes[node_idx].indices = indices;
        return node_idx;
    }

    tree.nodes[node_idx].split_dim = split_dim;
    tree.nodes[node_idx].split_val = split_val;

    const int32_t left_child = build_recursive(tree, left_idx, depth + 1, rng_state);
    const int32_t right_child = build_recursive(tree, right_idx, depth + 1, rng_state);

    tree.nodes[node_idx].left = left_child;
    tree.nodes[node_idx].right = right_child;

    return node_idx;
}

std::vector<std::vector<DMatch>> ApproxNearestNeighborIndex::knn_search(
    const DescriptorMatrix& queries,
    int32_t k
) const {
    if (empty() || queries.empty() || k <= 0) {
        return {};
    }

    const int32_t n_queries = queries.rows;
    const int32_t effective_k = std::min(k, num_items_);
    const int32_t num_trees = static_cast<int32_t>(trees_.size());

    std::vector<std::vector<DMatch>> results(n_queries);

    struct QueueItem {
        float dist;
        int32_t tree_idx;
        int32_t node_idx;

        bool operator>(const QueueItem& other) const noexcept {
            return dist > other.dist;
        }
    };

    // Bitset or lookup for checked item tracking
    std::vector<int32_t> checked_epoch(num_items_, -1);

    for (int32_t q = 0; q < n_queries; ++q) {
        std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pqueue;
        std::vector<DMatch> top_k;
        top_k.reserve(effective_k);

        // Push roots of all trees into priority search queue
        for (int32_t t = 0; t < num_trees; ++t) {
            if (trees_[t].root != -1) {
                pqueue.push({0.0f, t, trees_[t].root});
            }
        }

        int32_t checks_done = 0;

        while (!pqueue.empty() && checks_done < params_.checks) {
            auto item = pqueue.top();
            pqueue.pop();

            const auto& tree = trees_[item.tree_idx];
            int32_t curr = item.node_idx;

            // Traverse down to leaf node
            while (!tree.nodes[curr].is_leaf()) {
                const auto& node = tree.nodes[curr];
                const float q_val = get_dim_val(queries, q, node.split_dim);
                const float plane_dist = std::abs(q_val - node.split_val);

                int32_t best_child = node.left;
                int32_t other_child = node.right;

                if (q_val > node.split_val) {
                    best_child = node.right;
                    other_child = node.left;
                }

                if (other_child != -1) {
                    pqueue.push({item.dist + plane_dist, item.tree_idx, other_child});
                }
                curr = best_child;
            }

            // Inspect leaf items
            const auto& leaf = tree.nodes[curr];
            for (int32_t item_id : leaf.indices) {
                if (checked_epoch[item_id] == q) continue; // Already evaluated for this query
                checked_epoch[item_id] = q;

                const float dist = calc_dist(dataset_, item_id, queries, q);

                // Insert into top_k
                auto it = std::lower_bound(top_k.begin(), top_k.end(), DMatch(q, item_id, dist),
                    [](const DMatch& a, const DMatch& b) noexcept {
                        if (a.distance != b.distance) return a.distance < b.distance;
                        return a.train_idx < b.train_idx;
                    });

                if (it != top_k.end() || static_cast<int32_t>(top_k.size()) < effective_k) {
                    top_k.insert(it, DMatch(q, item_id, dist));
                    if (static_cast<int32_t>(top_k.size()) > effective_k) {
                        top_k.pop_back();
                    }
                }
            }

            ++checks_done;
        }

        results[q] = std::move(top_k);
    }

    return results;
}

float ApproxNearestNeighborIndex::compute_recall_against_exact(
    const DescriptorMatrix& queries,
    int32_t k
) const {
    if (empty() || queries.empty() || k <= 0) return 0.0f;

    // Exact ground truth from Brute-Force Matcher
    const auto exact_matches = match_knn(queries, dataset_, k, dataset_.metric);
    const auto approx_matches = knn_search(queries, k);

    int32_t total_correct = 0;
    int32_t total_expected = 0;

    for (size_t q = 0; q < exact_matches.size(); ++q) {
        const auto& exact = exact_matches[q];
        const auto& approx = approx_matches[q];

        for (const auto& e : exact) {
            ++total_expected;
            for (const auto& a : approx) {
                if (a.train_idx == e.train_idx) {
                    ++total_correct;
                    break;
                }
            }
        }
    }

    if (total_expected == 0) return 0.0f;
    return static_cast<float>(total_correct) / static_cast<float>(total_expected);
}

} // namespace stv::cv
