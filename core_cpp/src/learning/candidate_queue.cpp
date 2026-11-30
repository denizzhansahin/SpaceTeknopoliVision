// core_cpp/src/learning/candidate_queue.cpp
#include "stv/learning/candidate_queue.hpp"

#include <algorithm>

namespace stv::learning {

CandidateQueue::CandidateQueue(
    size_t max_capacity,
    size_t max_per_sequence,
    size_t min_hamming_dist
)
    : max_capacity_(max_capacity),
      max_per_sequence_(max_per_sequence),
      min_hamming_dist_(min_hamming_dist) {}

void CandidateQueue::clear() noexcept {
    items_.clear();
    sequence_counts_.clear();
}

float CandidateQueue::compute_acquisition_score(
    const CandidateMetrics& m,
    const AcquisitionWeights& w
) noexcept {
    float numerator = (
        w.w_uncertainty * m.uncertainty +
        w.w_diversity * m.diversity +
        w.w_disagreement * m.disagreement +
        w.w_coverage_deficit * m.coverage_deficit
    );
    float denominator = m.labeling_cost + w.epsilon;
    return (denominator > 0.0f) ? (numerator / denominator) : 0.0f;
}

size_t CandidateQueue::compute_hamming_distance(uint64_t h1, uint64_t h2) noexcept {
    uint64_t diff = h1 ^ h2;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<size_t>(__builtin_popcountll(diff));
#else
    size_t dist = 0;
    while (diff) {
        dist += (diff & 1ULL);
        diff >>= 1ULL;
    }
    return dist;
#endif
}

bool CandidateQueue::is_near_duplicate(uint64_t perceptual_hash) const noexcept {
    for (const auto& item : items_) {
        if (compute_hamming_distance(item.perceptual_hash, perceptual_hash) < min_hamming_dist_) {
            return true;
        }
    }
    return false;
}

size_t CandidateQueue::sequence_count(uint64_t sequence_id) const noexcept {
    auto it = sequence_counts_.find(sequence_id);
    return (it != sequence_counts_.end()) ? it->second : 0;
}

bool CandidateQueue::push(
    uint64_t sample_id,
    uint64_t sequence_id,
    uint64_t timestamp_ns,
    const CandidateMetrics& metrics,
    uint64_t perceptual_hash,
    const AcquisitionWeights& weights
) {
    // 1. Near duplicate rejection
    if (is_near_duplicate(perceptual_hash)) {
        return false;
    }

    // 2. Sequence quota gating
    if (sequence_count(sequence_id) >= max_per_sequence_) {
        return false;
    }

    float score = compute_acquisition_score(metrics, weights);

    QueueItem item;
    item.sample_id = sample_id;
    item.sequence_id = sequence_id;
    item.timestamp_ns = timestamp_ns;
    item.perceptual_hash = perceptual_hash;
    item.acquisition_score = score;
    item.metrics = metrics;

    if (items_.size() < max_capacity_) {
        items_.push_back(item);
        sequence_counts_[sequence_id]++;
        return true;
    }

    // Capacity full: find item with lowest acquisition score
    auto min_it = std::min_element(items_.begin(), items_.end(), [](const QueueItem& a, const QueueItem& b) {
        return a.acquisition_score < b.acquisition_score;
    });

    if (min_it != items_.end() && score > min_it->acquisition_score) {
        // Evict min item
        uint64_t evicted_seq = min_it->sequence_id;
        if (sequence_counts_[evicted_seq] > 0) {
            sequence_counts_[evicted_seq]--;
        }
        *min_it = item;
        sequence_counts_[sequence_id]++;
        return true;
    }

    return false;
}

std::vector<QueueItem> CandidateQueue::pop_top_k(size_t k) {
    if (items_.empty() || k == 0) {
        return {};
    }

    // Sort descending by acquisition score
    std::sort(items_.begin(), items_.end(), [](const QueueItem& a, const QueueItem& b) {
        return a.acquisition_score > b.acquisition_score;
    });

    size_t count = std::min(k, items_.size());
    std::vector<QueueItem> top(items_.begin(), items_.begin() + count);

    // Remove top items from queue and update sequence counts
    for (size_t i = 0; i < count; ++i) {
        uint64_t seq = items_[i].sequence_id;
        if (sequence_counts_[seq] > 0) {
            sequence_counts_[seq]--;
        }
    }
    items_.erase(items_.begin(), items_.begin() + count);

    return top;
}

} // namespace stv::learning
