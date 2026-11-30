#include "test_framework.hpp"
#include "stv/memory/open_set_discovery.hpp"
#include <vector>

using namespace stv::memory;

STV_TEST(SpatialOpenSetPhase12, ObjectnessQualityGateValidAndInvalid) {
    // 1. High-quality physical object mask
    auto q_valid = evaluate_objectness_quality(850.0f, 0.22f, 0.19f);
    ASSERT_TRUE(q_valid.is_valid);
    ASSERT_TRUE(q_valid.composite_score > 0.5f);

    // 2. Degenerate tiny mask (e.g. noise artifact, area = 40 < 100)
    auto q_tiny = evaluate_objectness_quality(40.0f, 0.22f, 0.19f);
    ASSERT_FALSE(q_tiny.is_valid);

    // 3. Low contrast / flat background proposal (variance = 0.01 < 0.05)
    auto q_flat = evaluate_objectness_quality(850.0f, 0.01f, 0.19f);
    ASSERT_FALSE(q_flat.is_valid);

    // 4. Blurred / edge-less proposal (edge_sharpness = 0.02 < 0.08)
    auto q_blur = evaluate_objectness_quality(850.0f, 0.22f, 0.02f);
    ASSERT_FALSE(q_blur.is_valid);
}

STV_TEST(SpatialOpenSetPhase12, PrototypeNoveltyScoring) {
    // 3 Known Class Prototypes in 4-dimensional feature space
    // Class 0: [1, 0, 0, 0]
    // Class 1: [0, 1, 0, 0]
    // Class 2: [0, 0, 1, 0]
    std::vector<float> prototypes = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f
    };

    // 1. Known instance (resembling Class 0)
    std::vector<float> known_emb = {0.96f, 0.10f, 0.0f, 0.0f};
    auto res_known = compute_prototype_novelty(known_emb.data(), 4, prototypes.data(), 3, 0.40f);
    ASSERT_FALSE(res_known.is_unknown_candidate);
    ASSERT_EQ(res_known.nearest_prototype_idx, 0);
    ASSERT_TRUE(res_known.novelty_score < 0.15f);
    ASSERT_TRUE(res_known.max_similarity > 0.85f);

    // 2. Completely novel/unseen object instance along dimension 3 [0, 0, 0, 1]
    std::vector<float> novel_emb = {0.0f, 0.0f, 0.05f, 0.98f};
    auto res_novel = compute_prototype_novelty(novel_emb.data(), 4, prototypes.data(), 3, 0.40f);
    ASSERT_TRUE(res_novel.is_unknown_candidate);
    ASSERT_TRUE(res_novel.novelty_score > 0.70f);
}

STV_TEST(SpatialOpenSetPhase12, ClusterAffinityAndAmbiguity) {
    float pos_a[3] = {1.0f, 2.0f, 0.5f};
    float emb_a[4] = {0.0f, 0.0f, 0.1f, 0.95f};

    // 1. Same novel object from slight camera viewpoint shift (10 cm away, high similarity)
    float pos_b[3] = {1.06f, 2.04f, 0.51f}; // dist ~ 0.07m <= 0.30m
    float emb_b[4] = {0.02f, 0.01f, 0.12f, 0.94f}; // cosine dist ~ 0.001 <= 0.25

    auto aff_merge = compute_cluster_affinity(pos_a, pos_b, emb_a, emb_b, 4);
    ASSERT_TRUE(aff_merge.should_merge);
    ASSERT_FALSE(aff_merge.ambiguous);
    ASSERT_TRUE(aff_merge.spatial_distance < 0.10f);
    ASSERT_TRUE(aff_merge.cosine_distance < 0.05f);

    // 2. Distant novel object in another room (2 meters away)
    float pos_c[3] = {3.0f, 2.0f, 0.5f}; // dist = 2.0m > 0.30m
    auto aff_distant = compute_cluster_affinity(pos_a, pos_c, emb_a, emb_b, 4);
    ASSERT_FALSE(aff_distant.should_merge);

    // 3. Ambiguous candidate on margin boundary (dist = 0.29m near 0.30m threshold)
    float pos_d[3] = {1.29f, 2.0f, 0.5f}; // dist = 0.29m
    auto aff_ambig = compute_cluster_affinity(pos_a, pos_d, emb_a, emb_b, 4, 0.30f, 0.25f, 0.08f);
    ASSERT_TRUE(aff_ambig.ambiguous);
    ASSERT_FALSE(aff_ambig.should_merge);
}
