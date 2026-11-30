#include "stv/cv/bf_matcher.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace stv::cv {

namespace {

// Fast bitwise Hamming distance using 64-bit hardware popcount
inline float compute_hamming_distance(const uint8_t* a, const uint8_t* b, int32_t bytes) noexcept {
    int32_t dist = 0;
    int32_t i = 0;

    for (; i + 8 <= bytes; i += 8) {
        uint64_t v_a, v_b;
        std::memcpy(&v_a, a + i, sizeof(uint64_t));
        std::memcpy(&v_b, b + i, sizeof(uint64_t));
        dist += __builtin_popcountll(v_a ^ v_b);
    }

    for (; i < bytes; ++i) {
        dist += __builtin_popcount(static_cast<uint32_t>(a[i] ^ b[i]));
    }

    return static_cast<float>(dist);
}

// 2-bit symbol Hamming distance
inline float compute_hamming2_distance(const uint8_t* a, const uint8_t* b, int32_t bytes) noexcept {
    int32_t dist = 0;
    for (int32_t i = 0; i < bytes; ++i) {
        uint8_t x = a[i] ^ b[i];
        // Test 4 2-bit pairs in the byte
        if (x & 0x03) ++dist;
        if (x & 0x0C) ++dist;
        if (x & 0x30) ++dist;
        if (x & 0xC0) ++dist;
    }
    return static_cast<float>(dist);
}

// L1 Manhattan distance
inline float compute_l1_distance(
    const DescriptorMatrix& query,
    int32_t q_idx,
    const DescriptorMatrix& train,
    int32_t t_idx
) noexcept {
    float sum = 0.0f;
    const int32_t cols = query.cols;

    if (query.type == DescriptorType::FLOAT_32) {
        const float* q = query.row_f32(q_idx);
        const float* t = train.row_f32(t_idx);
        for (int32_t c = 0; c < cols; ++c) {
            sum += std::abs(q[c] - t[c]);
        }
    } else {
        const uint8_t* q = query.row_u8(q_idx);
        const uint8_t* t = train.row_u8(t_idx);
        for (int32_t c = 0; c < cols; ++c) {
            sum += static_cast<float>(std::abs(static_cast<int32_t>(q[c]) - static_cast<int32_t>(t[c])));
        }
    }
    return sum;
}

// L2 Euclidean distance
inline float compute_l2_distance(
    const DescriptorMatrix& query,
    int32_t q_idx,
    const DescriptorMatrix& train,
    int32_t t_idx
) noexcept {
    float sum_sq = 0.0f;
    const int32_t cols = query.cols;

    if (query.type == DescriptorType::FLOAT_32) {
        const float* q = query.row_f32(q_idx);
        const float* t = train.row_f32(t_idx);
        for (int32_t c = 0; c < cols; ++c) {
            const float diff = q[c] - t[c];
            sum_sq += diff * diff;
        }
    } else {
        const uint8_t* q = query.row_u8(q_idx);
        const uint8_t* t = train.row_u8(t_idx);
        for (int32_t c = 0; c < cols; ++c) {
            const int32_t diff = static_cast<int32_t>(q[c]) - static_cast<int32_t>(t[c]);
            sum_sq += static_cast<float>(diff * diff);
        }
    }
    return std::sqrt(sum_sq);
}

// Evaluates metric distance between a query row and a train row
inline float evaluate_distance(
    const DescriptorMatrix& query,
    int32_t q_idx,
    const DescriptorMatrix& train,
    int32_t t_idx,
    DescriptorMetric metric
) noexcept {
    switch (metric) {
        case DescriptorMetric::HAMMING:
            return compute_hamming_distance(query.row_u8(q_idx), train.row_u8(t_idx), query.cols);
        case DescriptorMetric::HAMMING2:
            return compute_hamming2_distance(query.row_u8(q_idx), train.row_u8(t_idx), query.cols);
        case DescriptorMetric::L1:
            return compute_l1_distance(query, q_idx, train, t_idx);
        case DescriptorMetric::L2:
        default:
            return compute_l2_distance(query, q_idx, train, t_idx);
    }
}

// Inserts a new candidate into small sorted fixed-size top-k buffer
inline void insert_top_k(DMatch* top_k, int32_t& count, int32_t k, const DMatch& candidate) noexcept {
    int32_t pos = 0;
    while (pos < count && (top_k[pos].distance < candidate.distance ||
           (top_k[pos].distance == candidate.distance && top_k[pos].train_idx < candidate.train_idx))) {
        ++pos;
    }

    if (pos < k) {
        const int32_t move_count = std::min(count, k - 1) - pos;
        if (move_count > 0) {
            std::memmove(&top_k[pos + 1], &top_k[pos], static_cast<size_t>(move_count) * sizeof(DMatch));
        }
        top_k[pos] = candidate;
        if (count < k) ++count;
    }
}

} // anonymous namespace

std::vector<std::vector<DMatch>> match_knn(
    const DescriptorMatrix& query,
    const DescriptorMatrix& train,
    int32_t k,
    DescriptorMetric metric,
    ScratchArena* /*scratch*/
) {
    if (query.empty() || train.empty() || k <= 0 || query.cols != train.cols || query.type != train.type) {
        return {};
    }

    const int32_t n_query = query.rows;
    const int32_t n_train = train.rows;
    const int32_t effective_k = std::min(k, n_train);

    std::vector<std::vector<DMatch>> all_matches(n_query);

    // Stack-allocated top-k buffer for small k (common k=1, 2)
    std::vector<DMatch> heap_buffer;
    DMatch stack_buffer[8];
    DMatch* k_buffer = (effective_k <= 8) ? stack_buffer : nullptr;
    if (!k_buffer) {
        heap_buffer.resize(effective_k);
        k_buffer = heap_buffer.data();
    }

    for (int32_t q = 0; q < n_query; ++q) {
        int32_t current_count = 0;

        for (int32_t t = 0; t < n_train; ++t) {
            const float dist = evaluate_distance(query, q, train, t, metric);
            insert_top_k(k_buffer, current_count, effective_k, DMatch(q, t, dist));
        }

        all_matches[q].assign(k_buffer, k_buffer + current_count);
    }

    return all_matches;
}

std::vector<DMatch> match_descriptors(
    const DescriptorMatrix& query,
    const DescriptorMatrix& train,
    const MatcherParams& params,
    ScratchArena* scratch
) {
    if (query.empty() || train.empty() || query.cols != train.cols || query.type != train.type) {
        return {};
    }

    const int32_t n_query = query.rows;
    const int32_t n_train = train.rows;
    const DescriptorMetric metric = params.metric;

    // Fast path: Mutual cross-check computation
    std::vector<int32_t> train_best_query;
    if (params.cross_check) {
        train_best_query.assign(n_train, -1);
        std::vector<float> train_best_dist(n_train, 1e30f);

        for (int32_t t = 0; t < n_train; ++t) {
            for (int32_t q = 0; q < n_query; ++q) {
                const float dist = evaluate_distance(query, q, train, t, metric);
                if (dist < train_best_dist[t]) {
                    train_best_dist[t] = dist;
                    train_best_query[t] = q;
                }
            }
        }
    }

    // Determine query-to-train matches with top-2 search for ratio test
    const int32_t search_k = (params.ratio_threshold > 0.0f && n_train >= 2) ? 2 : 1;
    auto knn_results = match_knn(query, train, search_k, metric, scratch);

    std::vector<DMatch> verified_matches;
    verified_matches.reserve(n_query);

    for (int32_t q = 0; q < n_query; ++q) {
        const auto& candidates = knn_results[q];
        if (candidates.empty()) continue;

        const auto& best_match = candidates[0];

        // Max distance filter
        if (best_match.distance > params.max_distance) {
            continue;
        }

        // Lowe's ratio test: d1 / d2 < ratio_threshold
        if (search_k >= 2 && candidates.size() >= 2 && params.ratio_threshold > 0.0f) {
            const float d1 = candidates[0].distance;
            const float d2 = candidates[1].distance;

            if (d2 <= 0.0f) {
                // If both distances are zero, exact duplicate -> accept
                if (d1 > 0.0f) continue;
            } else if ((d1 / d2) >= params.ratio_threshold) {
                continue; // Failed ratio test
            }
        }

        // Mutual cross-check verification: q -> t and t -> q
        if (params.cross_check) {
            const int32_t best_t = best_match.train_idx;
            if (train_best_query[best_t] != q) {
                continue; // Not mutual nearest neighbor
            }
        }

        verified_matches.push_back(best_match);
    }

    return verified_matches;
}

} // namespace stv::cv
