// core_cpp/include/stv/memory/vector_index.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace stv::memory {

enum class VectorMetric : uint8_t {
    COSINE = 0,
    INNER_PRODUCT = 1,
    EUCLIDEAN_L2 = 2
};

struct VectorRecord {
    std::string embedding_id;
    uint64_t entity_id_hash{0};
    uint64_t timestamp_ns{0};
    float quality_score{1.0f};
    std::vector<float> vector;
};

struct QueryResult {
    size_t index{0};
    std::string embedding_id;
    uint64_t entity_id_hash{0};
    float similarity{0.0f};
};

class VectorIndex {
public:
    explicit VectorIndex(size_t dimension = 256, VectorMetric metric = VectorMetric::COSINE);
    ~VectorIndex() = default;

    // Non-copyable, movable
    VectorIndex(const VectorIndex&) = delete;
    VectorIndex& operator=(const VectorIndex&) = delete;
    VectorIndex(VectorIndex&&) noexcept = default;
    VectorIndex& operator=(VectorIndex&&) noexcept = default;

    size_t dimension() const noexcept { return dimension_; }
    VectorMetric metric() const noexcept { return metric_; }
    size_t size() const noexcept { return records_.size(); }
    bool empty() const noexcept { return records_.empty(); }

    void clear() noexcept;

    // Insertion
    bool add(
        const std::string& embedding_id,
        const float* data,
        size_t dim,
        uint64_t entity_id_hash = 0,
        uint64_t timestamp_ns = 0,
        float quality = 1.0f
    );

    // K-Nearest Neighbor retrieval
    std::vector<QueryResult> query_top_k(
        const float* query_data,
        size_t dim,
        size_t k,
        float min_similarity = -1.0f
    ) const;

    // Filtered K-NN retrieval (by entity_id_hash and time range)
    std::vector<QueryResult> query_filtered(
        const float* query_data,
        size_t dim,
        size_t k,
        uint64_t entity_id_hash = 0,
        uint64_t min_timestamp = 0,
        uint64_t max_timestamp = UINT64_MAX,
        float min_similarity = -1.0f
    ) const;

    // Static math helpers
    static float compute_cosine(const float* a, const float* b, size_t dim) noexcept;
    static float compute_inner_product(const float* a, const float* b, size_t dim) noexcept;
    static float compute_l2_distance(const float* a, const float* b, size_t dim) noexcept;
    static void normalize_vector(float* v, size_t dim) noexcept;

private:
    size_t dimension_{256};
    VectorMetric metric_{VectorMetric::COSINE};
    std::vector<VectorRecord> records_;
};

} // namespace stv::memory
