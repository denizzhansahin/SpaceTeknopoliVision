// tests/cpp/test_spatial_learning_phase17.cpp
#include "test_framework.hpp"
#include "stv/learning/candidate_queue.hpp"

using namespace stv::learning;

STV_TEST(SpatialLearningPhase17, AcquisitionScoreCalculation) {
    CandidateMetrics m;
    m.uncertainty = 0.8f;
    m.diversity = 0.6f;
    m.disagreement = 0.2f;
    m.coverage_deficit = 0.4f;
    m.labeling_cost = 1.0f;

    AcquisitionWeights w;
    w.w_uncertainty = 0.40f;
    w.w_diversity = 0.30f;
    w.w_disagreement = 0.15f;
    w.w_coverage_deficit = 0.15f;
    w.epsilon = 0.01f;

    float score = CandidateQueue::compute_acquisition_score(m, w);
    // (0.40*0.8 + 0.30*0.6 + 0.15*0.2 + 0.15*0.4) / (1.0 + 0.01) = 0.59 / 1.01 = 0.584158
    ASSERT_NEAR(score, 0.584158f, 1e-4);
}

STV_TEST(SpatialLearningPhase17, NearDuplicateHammingFilter) {
    CandidateQueue queue(10, 5, 4);

    uint64_t hash1 = 0x0000000000000001ULL;
    uint64_t hash2 = 0x0000000000000003ULL; // diff = 2 bits (dist = 1 < 4)
    uint64_t hash3 = 0x00000000000000FFULL; // diff = 7 bits (dist = 7 >= 4)

    CandidateMetrics m;
    m.uncertainty = 0.5f;

    // 1. First sample accepted
    ASSERT_TRUE(queue.push(101, 1, 1000, m, hash1));
    ASSERT_EQ(queue.size(), 1);

    // 2. Near-duplicate (dist < 4) rejected
    ASSERT_FALSE(queue.push(102, 1, 1033, m, hash2));
    ASSERT_EQ(queue.size(), 1);

    // 3. Distinct sample (dist >= 4) accepted
    ASSERT_TRUE(queue.push(103, 1, 1066, m, hash3));
    ASSERT_EQ(queue.size(), 2);
}

STV_TEST(SpatialLearningPhase17, SequenceQuotaLimit) {
    CandidateQueue queue(10, 2, 1); // max 2 samples per sequence

    CandidateMetrics m;
    m.uncertainty = 0.5f;

    uint64_t seq_a = 1001;
    uint64_t seq_b = 2002;

    // First 2 from seq_a accepted
    ASSERT_TRUE(queue.push(1, seq_a, 100, m, 0x10));
    ASSERT_TRUE(queue.push(2, seq_a, 200, m, 0x20));
    ASSERT_EQ(queue.sequence_count(seq_a), 2);

    // 3rd from seq_a rejected by quota
    ASSERT_FALSE(queue.push(3, seq_a, 300, m, 0x40));
    ASSERT_EQ(queue.sequence_count(seq_a), 2);

    // 1st from seq_b accepted
    ASSERT_TRUE(queue.push(4, seq_b, 400, m, 0x80));
    ASSERT_EQ(queue.sequence_count(seq_b), 1);
    ASSERT_EQ(queue.size(), 3);
}

STV_TEST(SpatialLearningPhase17, PriorityTopKOrdering) {
    CandidateQueue queue(10, 10, 1);

    CandidateMetrics m_low;
    m_low.uncertainty = 0.1f;
    m_low.labeling_cost = 1.0f;

    CandidateMetrics m_mid;
    m_mid.uncertainty = 0.5f;
    m_mid.labeling_cost = 1.0f;

    CandidateMetrics m_high;
    m_high.uncertainty = 0.95f;
    m_high.labeling_cost = 1.0f;

    queue.push(1, 1, 100, m_low, 0x01);
    queue.push(2, 1, 200, m_high, 0x02);
    queue.push(3, 1, 300, m_mid, 0x04);
    ASSERT_EQ(queue.size(), 3);

    auto top2 = queue.pop_top_k(2);
    ASSERT_EQ(top2.size(), 2);
    ASSERT_EQ(top2[0].sample_id, 2); // highest score (uncertainty 0.95)
    ASSERT_EQ(top2[1].sample_id, 3); // mid score (uncertainty 0.5)

    // 1 item remaining
    ASSERT_EQ(queue.size(), 1);
    auto last = queue.pop_top_k(1);
    ASSERT_EQ(last.size(), 1);
    ASSERT_EQ(last[0].sample_id, 1);
    ASSERT_TRUE(queue.empty());
}
