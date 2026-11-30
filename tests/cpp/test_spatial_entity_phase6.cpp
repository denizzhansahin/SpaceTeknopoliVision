// tests/cpp/test_spatial_entity_phase6.cpp
#include "test_framework.hpp"
#include "stv/memory/entity_store.hpp"
#include <vector>
#include <cmath>

using namespace stv;
using namespace stv::memory;

namespace {

std::vector<float> make_normalized_vector(const std::vector<float>& raw) {
    float norm = 0.0f;
    for (float v : raw) norm += v * v;
    norm = std::sqrt(norm);
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        out[i] = (norm > 1e-6f) ? (raw[i] / norm) : 0.0f;
    }
    return out;
}

} // namespace

STV_TEST(SpatialEntityPhase6, SPAT_T008_ThreeIdenticalPhonesWithDistinctMarks) {
    // SPAT-T008: 3 phones of the same model ("iphone_15") with distinct visible marks
    MultiEvidenceMatcher matcher;

    // Entity 1: Blue sticker
    EntityRecord e1;
    e1.entity_id = 101;
    e1.canonical_label = "iphone_15";
    e1.add_alias("phone_blue_sticker");
    e1.view_bank.add_view({1, 101, 1000, make_normalized_vector({0.9f, 0.1f, 0.1f, 0.0f}), 1.0f, 0.0f});

    // Entity 2: Red case
    EntityRecord e2;
    e2.entity_id = 102;
    e2.canonical_label = "iphone_15";
    e2.add_alias("phone_red_case");
    e2.view_bank.add_view({2, 102, 1000, make_normalized_vector({0.1f, 0.9f, 0.1f, 0.0f}), 1.0f, 0.0f});

    // Entity 3: Green bumper
    EntityRecord e3;
    e3.entity_id = 103;
    e3.canonical_label = "iphone_15";
    e3.add_alias("phone_green_bumper");
    e3.view_bank.add_view({3, 103, 1000, make_normalized_vector({0.1f, 0.1f, 0.9f, 0.0f}), 1.0f, 0.0f});

    std::vector<EntityRecord> store = {e1, e2, e3};

    // Tracklet observation matching Entity 2 (red case)
    TrackletInput t_red;
    t_red.track_id = 1;
    t_red.class_label = "iphone_15";
    t_red.embedding = make_normalized_vector({0.15f, 0.88f, 0.12f, 0.0f});

    auto res2 = matcher.match_tracklet(t_red, store, {});
    ASSERT_EQ(static_cast<int>(res2.decision), static_cast<int>(IdentityDecisionState::Matched));
    ASSERT_EQ(res2.candidate_entity_id, 102u);
    ASSERT_TRUE(res2.runner_up_margin >= 0.20f);

    // Tracklet observation matching Entity 1 (blue sticker)
    TrackletInput t_blue;
    t_blue.track_id = 2;
    t_blue.class_label = "iphone_15";
    t_blue.embedding = make_normalized_vector({0.89f, 0.12f, 0.08f, 0.0f});

    auto res1 = matcher.match_tracklet(t_blue, store, {});
    ASSERT_EQ(static_cast<int>(res1.decision), static_cast<int>(IdentityDecisionState::Matched));
    ASSERT_EQ(res1.candidate_entity_id, 101u);
    ASSERT_TRUE(res1.runner_up_margin >= 0.20f);
}

STV_TEST(SpatialEntityPhase6, SPAT_T009_VisuallyIndistinguishableObjectsAmbiguous) {
    // SPAT-T009: 2 visually indistinguishable phones
    // The matcher must NOT force a false match; it must declare AmbiguousHold
    MultiEvidenceMatcher matcher;

    EntityRecord e1;
    e1.entity_id = 201;
    e1.canonical_label = "black_phone";
    e1.view_bank.add_view({1, 201, 1000, make_normalized_vector({0.80f, 0.20f, 0.10f}), 0.95f, 0.0f});

    EntityRecord e2;
    e2.entity_id = 202;
    e2.canonical_label = "black_phone";
    // Almost identical appearance: cosine similarity > 0.99
    e2.view_bank.add_view({2, 202, 1000, make_normalized_vector({0.81f, 0.20f, 0.10f}), 0.95f, 0.0f});

    std::vector<EntityRecord> store = {e1, e2};

    TrackletInput query;
    query.track_id = 5;
    query.class_label = "black_phone";
    query.embedding = make_normalized_vector({0.805f, 0.20f, 0.10f});

    auto res = matcher.match_tracklet(query, store, {});
    ASSERT_EQ(static_cast<int>(res.decision), static_cast<int>(IdentityDecisionState::AmbiguousHold));
    ASSERT_TRUE(res.runner_up_margin < matcher.config().ambiguity_margin);
    ASSERT_TRUE(res.competing_candidate_ids.size() >= 2u);
}

STV_TEST(SpatialEntityPhase6, CooccurrenceExclusivityNoCloning) {
    // Two tracklets in the same frame cannot be assigned to the same persistent physical entity
    MultiEvidenceMatcher matcher;

    EntityRecord e1;
    e1.entity_id = 301;
    e1.canonical_label = "tool";
    e1.view_bank.add_view({1, 301, 1000, make_normalized_vector({1.0f, 0.0f, 0.0f}), 1.0f, 0.0f});

    std::vector<EntityRecord> store = {e1};

    TrackletInput t1;
    t1.track_id = 1;
    t1.class_label = "tool";
    t1.embedding = make_normalized_vector({0.95f, 0.0f, 0.0f});

    // Tracklet 1 claims Entity 301 in this frame
    auto res1 = matcher.match_tracklet(t1, store, {});
    ASSERT_EQ(static_cast<int>(res1.decision), static_cast<int>(IdentityDecisionState::Matched));
    ASSERT_EQ(res1.candidate_entity_id, 301u);

    // Tracklet 2 in the same frame with identical appearance
    TrackletInput t2;
    t2.track_id = 2;
    t2.class_label = "tool";
    t2.embedding = make_normalized_vector({0.95f, 0.0f, 0.0f});

    // Entity 301 is already active in this frame -> must be rejected from matching Entity 301!
    auto res2 = matcher.match_tracklet(t2, store, {301u});
    ASSERT_EQ(static_cast<int>(res2.decision), static_cast<int>(IdentityDecisionState::NewProvisional));
    ASSERT_NE(res2.candidate_entity_id, 301u);
}

STV_TEST(SpatialEntityPhase6, MultiViewBankDiversityPruning) {
    // Tests that MultiViewBank keeps diverse angles when max_views is reached
    MultiViewBank bank(4); // max 4 views

    // Add 4 views
    bank.add_view({1, 1, 100, make_normalized_vector({1.0f, 0.0f, 0.0f}), 0.9f, 0.0f}); // View 0 deg
    bank.add_view({2, 1, 200, make_normalized_vector({0.0f, 1.0f, 0.0f}), 0.9f, 1.57f}); // View 90 deg
    bank.add_view({3, 1, 300, make_normalized_vector({0.0f, 0.0f, 1.0f}), 0.9f, 3.14f}); // View 180 deg
    bank.add_view({4, 1, 400, make_normalized_vector({0.707f, 0.707f, 0.0f}), 0.9f, 0.78f}); // View 45 deg

    ASSERT_EQ(bank.size(), 4u);

    // Add a near-duplicate of View 0 deg
    bank.add_view({5, 1, 500, make_normalized_vector({0.99f, 0.05f, 0.0f}), 0.85f, 0.05f});
    ASSERT_EQ(bank.size(), 4u);

    // Verify all distinct views can still match with high cosine similarity
    ASSERT_TRUE(bank.max_cosine_similarity(make_normalized_vector({1.0f, 0.0f, 0.0f})) >= 0.90f);
    ASSERT_TRUE(bank.max_cosine_similarity(make_normalized_vector({0.0f, 1.0f, 0.0f})) >= 0.90f);
    ASSERT_TRUE(bank.max_cosine_similarity(make_normalized_vector({0.0f, 0.0f, 1.0f})) >= 0.90f);
}

STV_TEST(SpatialEntityPhase6, EntityRecordAliasAndTombstone) {
    EntityRecord record;
    record.entity_id = 501;
    record.canonical_label = "generic_robot";

    ASSERT_FALSE(record.has_alias("spot"));
    record.add_alias("spot", false);
    ASSERT_TRUE(record.has_alias("spot"));
    ASSERT_EQ(record.canonical_label, std::string("generic_robot"));

    record.add_alias("spot_v2", true);
    ASSERT_TRUE(record.has_alias("spot_v2"));
    ASSERT_EQ(record.canonical_label, std::string("spot_v2"));

    // Merge tombstone
    record.merged_into_entity_id = 999;
    record.status = IdentityStatus::Archived;
    ASSERT_EQ(record.merged_into_entity_id, 999u);
    ASSERT_EQ(static_cast<int>(record.status), static_cast<int>(IdentityStatus::Archived));
}
