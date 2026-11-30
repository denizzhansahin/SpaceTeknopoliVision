// core_cpp/src/memory/vector_index.cpp
#include "stv/memory/vector_index.hpp"

#include <algorithm>
#include <cmath>
#include <queue>

namespace stv::memory {

VectorIndex::VectorIndex(size_t dimension, VectorMetric metric)
    : dimension_(dimension), metric_(metric) {}

void VectorIndex::clear() noexcept {
    records_.clear();
}

void VectorIndex::normalize_vector(float* v, size_t dim) noexcept {
    if (!v || dim == 0) return;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        sum_sq += v[i] * v[i];
    }
    float norm = std::sqrt(sum_sq);
    if (norm > 1e-9f) {
        float inv_norm = 1.0f / norm;
        for (size_t i = 0; i < dim; ++i) {
            v[i] *= inv_norm;
        }
    }
}

float VectorIndex::compute_inner_product(const float* a, const float* b, size_t dim) noexcept {
    if (!a || !b || dim == 0) return 0.0f;
    float dot = 0.0f;
    size_t i = 0;
    // 4-way loop unroll
    for (; i + 3 < dim; i += 4) {
        dot += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
    }
    for (; i < dim; ++i) {
        dot += a[i] * b[i];
    }
    return dot;
}

float VectorIndex::compute_cosine(const float* a, const float* b, size_t dim) noexcept {
    if (!a || !b || dim == 0) return 0.0f;
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    return (denom > 1e-9f) ? (dot / denom) : 0.0f;
}

float VectorIndex::compute_l2_distance(const float* a, const float* b, size_t dim) noexcept {
    if (!a || !b || dim == 0) return 0.0f;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq);
}

bool VectorIndex::add(
    const std::string& embedding_id,
    const float* data,
    size_t dim,
    uint64_t entity_id_hash,
    uint64_t timestamp_ns,
    float quality
) {
    if (!data || dim != dimension_ || embedding_id.empty()) {
        return false;
    }

    VectorRecord rec;
    rec.embedding_id = embedding_id;
    rec.entity_id_hash = entity_id_hash;
    rec.timestamp_ns = timestamp_ns;
    rec.quality_score = quality;
    rec.vector.assign(data, data + dim);

    if (metric_ == VectorMetric::COSINE) {
        normalize_vector(rec.vector.data(), dim);
    }

    records_.push_back(std::move(rec));
    return true;
}

std::vector<QueryResult> VectorIndex::query_top_k(
    const float* query_data,
    size_t dim,
    size_t k,
    float min_similarity
) const {
    return query_filtered(query_data, dim, k, 0, 0, UINT64_MAX, min_similarity);
}

std::vector<QueryResult> VectorIndex::query_filtered(
    const float* query_data,
    size_t dim,
    size_t k,
    uint64_t entity_id_hash,
    uint64_t min_timestamp,
    uint64_t max_timestamp,
    float min_similarity
) const {
    if (!query_data || dim != dimension_ || k == 0 || records_.empty()) {
        return {};
    }

    std::vector<float> q_norm;
    const float* q_ptr = query_data;
    if (metric_ == VectorMetric::COSINE) {
        q_norm.assign(query_data, query_data + dim);
        normalize_vector(q_norm.data(), dim);
        q_ptr = q_norm.data();
    }

    // Min-heap pair: (score, record_index)
    // For COSINE and INNER_PRODUCT, higher score is better.
    // For EUCLIDEAN_L2, smaller distance is better (we invert score: -dist).
    auto comp = [](const std::pair<float, size_t>& left, const std::pair<float, size_t>& right) {
        return left.first > right.first; // min-heap by score
    };
    std::priority_queue<std::pair<float, size_t>, std::vector<std::pair<float, size_t>>, decltype(comp)> heap(comp);

    for (size_t idx = 0; idx < records_.size(); ++idx) {
        const auto& rec = records_[idx];

        // Entity filter
        if (entity_id_hash != 0 && rec.entity_id_hash != entity_id_hash) {
            continue;
        }

        // Timestamp filter
        if (rec.timestamp_ns < min_timestamp || rec.timestamp_ns > max_timestamp) {
            continue;
        }

        float score = 0.0f;
        if (metric_ == VectorMetric::COSINE) {
            // Already normalized
            score = compute_inner_product(q_ptr, rec.vector.data(), dim);
        } else if (metric_ == VectorMetric::INNER_PRODUCT) {
            score = compute_inner_product(q_ptr, rec.vector.data(), dim);
        } else { // EUCLIDEAN_L2
            float dist = compute_l2_distance(q_ptr, rec.vector.data(), dim);
            score = -dist; // invert for min-heap
        }

        // Threshold check
        if (metric_ != VectorMetric::EUCLIDEAN_L2 && score < min_similarity) {
            continue;
        }

        if (heap.size() < k) {
            heap.push({score, idx});
        } else if (score > heap.top().first) {
            heap.pop();
            heap.push({score, idx});
        }
    }

    std::vector<QueryResult> results;
    results.reserve(heap.size());
    while (!heap.empty()) {
        auto top = heap.top();
        heap.pop();
        const auto& rec = records_[top.second];
        float sim = (metric_ == VectorMetric::EUCLIDEAN_L2) ? (-top.first) : top.first;
        results.push_back({top.second, rec.embedding_id, rec.entity_id_hash, sim});
    }

    // Sort descending by similarity (for L2, ascending by distance)
    if (metric_ == VectorMetric::EUCLIDEAN_L2) {
        std::sort(results.begin(), results.end(), [](const QueryResult& a, const QueryResult& b) {
            return a.similarity < b.similarity;
        });
    } else {
        std::sort(results.begin(), results.end(), [](const QueryResult& a, const QueryResult& b) {
            return a.similarity > b.similarity;
        });
    }

    return results;
}

} // namespace stv::memory
