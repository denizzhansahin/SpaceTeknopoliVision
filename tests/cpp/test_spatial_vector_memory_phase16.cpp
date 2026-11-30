// tests/cpp/test_spatial_vector_memory_phase16.cpp
#include "test_framework.hpp"
#include "stv/memory/vector_index.hpp"

#include <cmath>
#include <vector>

using namespace stv::memory;

STV_TEST(SpatialVectorMemoryPhase16, MathMetricsCosineL2Dot) {
    constexpr size_t dim = 4;
    std::vector<float> a = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> b = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> c = {0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> d = {-1.0f, 0.0f, 0.0f, 0.0f};

    // Identical
    float cos_ab = VectorIndex::compute_cosine(a.data(), b.data(), dim);
    ASSERT_NEAR(cos_ab, 1.0f, 1e-5);

    float l2_ab = VectorIndex::compute_l2_distance(a.data(), b.data(), dim);
    ASSERT_NEAR(l2_ab, 0.0f, 1e-5);

    float dot_ab = VectorIndex::compute_inner_product(a.data(), b.data(), dim);
    ASSERT_NEAR(dot_ab, 1.0f, 1e-5);

    // Orthogonal
    float cos_ac = VectorIndex::compute_cosine(a.data(), c.data(), dim);
    ASSERT_NEAR(cos_ac, 0.0f, 1e-5);

    // Opposite
    float cos_ad = VectorIndex::compute_cosine(a.data(), d.data(), dim);
    ASSERT_NEAR(cos_ad, -1.0f, 1e-5);

    float l2_ad = VectorIndex::compute_l2_distance(a.data(), d.data(), dim);
    ASSERT_NEAR(l2_ad, 2.0f, 1e-5);
}

STV_TEST(SpatialVectorMemoryPhase16, TopKRetrievalAndRanking) {
    constexpr size_t dim = 16;
    VectorIndex index(dim, VectorMetric::COSINE);
    ASSERT_EQ(index.dimension(), dim);
    ASSERT_EQ(index.size(), 0);

    // Create 5 synthetic vectors
    for (size_t i = 1; i <= 5; ++i) {
        std::vector<float> vec(dim, 0.0f);
        vec[0] = static_cast<float>(i);
        vec[1] = 1.0f;
        std::string id = "emb_" + std::to_string(i);
        ASSERT_TRUE(index.add(id, vec.data(), dim, 100 + i, 1000 + i * 100, 0.95f));
    }
    ASSERT_EQ(index.size(), 5);

    // Query close to emb_5
    std::vector<float> q(dim, 0.0f);
    q[0] = 10.0f;
    q[1] = 1.0f;

    auto results = index.query_top_k(q.data(), dim, 3);
    ASSERT_EQ(results.size(), 3);

    // Top result should be emb_5
    ASSERT_EQ(results[0].embedding_id, "emb_5");
    ASSERT_TRUE(results[0].similarity >= results[1].similarity);
    ASSERT_TRUE(results[1].similarity >= results[2].similarity);
}

STV_TEST(SpatialVectorMemoryPhase16, FilteredRetrievalEntityAndTime) {
    constexpr size_t dim = 8;
    VectorIndex index(dim, VectorMetric::COSINE);

    uint64_t entity_phone = 0x1111;
    uint64_t entity_laptop = 0x2222;

    std::vector<float> v1(dim, 0.5f);
    std::vector<float> v2(dim, 0.6f);
    std::vector<float> v3(dim, 0.7f);

    index.add("phone_t100", v1.data(), dim, entity_phone, 100, 1.0f);
    index.add("phone_t200", v2.data(), dim, entity_phone, 200, 1.0f);
    index.add("laptop_t150", v3.data(), dim, entity_laptop, 150, 1.0f);

    std::vector<float> q(dim, 0.55f);

    // 1. Filter by entity_phone only
    auto res_phone = index.query_filtered(q.data(), dim, 10, entity_phone);
    ASSERT_EQ(res_phone.size(), 2);
    for (const auto& r : res_phone) {
        ASSERT_EQ(r.entity_id_hash, entity_phone);
    }

    // 2. Filter by time window [120, 180]
    auto res_time = index.query_filtered(q.data(), dim, 10, 0, 120, 180);
    ASSERT_EQ(res_time.size(), 1);
    ASSERT_EQ(res_time[0].embedding_id, "laptop_t150");

    // 3. Filter by entity_phone AND time window [150, 250]
    auto res_both = index.query_filtered(q.data(), dim, 10, entity_phone, 150, 250);
    ASSERT_EQ(res_both.size(), 1);
    ASSERT_EQ(res_both[0].embedding_id, "phone_t200");
}

STV_TEST(SpatialVectorMemoryPhase16, DimensionMismatchAndClear) {
    constexpr size_t dim = 16;
    VectorIndex index(dim, VectorMetric::COSINE);

    std::vector<float> wrong_vec(8, 1.0f);
    // Dim mismatch must fail
    ASSERT_FALSE(index.add("bad_dim", wrong_vec.data(), 8));

    std::vector<float> right_vec(dim, 1.0f);
    ASSERT_TRUE(index.add("good_dim", right_vec.data(), dim));
    ASSERT_EQ(index.size(), 1);

    index.clear();
    ASSERT_EQ(index.size(), 0);
    ASSERT_TRUE(index.empty());
}
