// core_cpp/include/stv/learning/candidate_queue.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_map>

namespace stv::learning {

struct AcquisitionWeights {
    float w_uncertainty{0.40f};
    float w_diversity{0.30f};
    float w_disagreement{0.15f};
    float w_coverage_deficit{0.15f};
    float epsilon{0.01f};
};

struct CandidateMetrics {
    float uncertainty{0.5f};
    float diversity{0.5f};
    float disagreement{0.0f};
    float coverage_deficit{0.0f};
    float labeling_cost{1.0f};
};

struct QueueItem {
    uint64_t sample_id{0};
    uint64_t sequence_id{0};
    uint64_t timestamp_ns{0};
    uint64_t perceptual_hash{0};
    float acquisition_score{0.0f};
    CandidateMetrics metrics;
};

class CandidateQueue {
public:
    explicit CandidateQueue(
        size_t max_capacity = 100,
        size_t max_per_sequence = 5,
        size_t min_hamming_dist = 4
    );
    ~CandidateQueue() = default;

    size_t size() const noexcept { return items_.size(); }
    bool empty() const noexcept { return items_.empty(); }
    size_t max_capacity() const noexcept { return max_capacity_; }
    size_t max_per_sequence() const noexcept { return max_per_sequence_; }

    void clear() noexcept;

    // Mathematics
    static float compute_acquisition_score(
        const CandidateMetrics& m,
        const AcquisitionWeights& w = AcquisitionWeights{}
    ) noexcept;

    static size_t compute_hamming_distance(uint64_t h1, uint64_t h2) noexcept;

    // Filter checks
    bool is_near_duplicate(uint64_t perceptual_hash) const noexcept;
    size_t sequence_count(uint64_t sequence_id) const noexcept;

    // Add candidate with near-duplicate and sequence quota gating
    bool push(
        uint64_t sample_id,
        uint64_t sequence_id,
        uint64_t timestamp_ns,
        const CandidateMetrics& metrics,
        uint64_t perceptual_hash,
        const AcquisitionWeights& weights = AcquisitionWeights{}
    );

    // Pop top-K highest scoring candidates
    std::vector<QueueItem> pop_top_k(size_t k);

private:
    size_t max_capacity_{100};
    size_t max_per_sequence_{5};
    size_t min_hamming_dist_{4};

    std::vector<QueueItem> items_;
    std::unordered_map<uint64_t, size_t> sequence_counts_;
};

} // namespace stv::learning
