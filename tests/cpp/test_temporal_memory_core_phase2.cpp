// tests/cpp/test_temporal_memory_core_phase2.cpp
#include "test_framework.hpp"
#include "stv/memory/temporal_memory_contracts.hpp"
#include "stv/memory/temporal_feature_cache.hpp"
#include "stv/memory/temporal_state_cache.hpp"
#include "stv/memory/spatial_entity_memory.hpp"
#include "stv/memory/memory_coordinator.hpp"

#include <cmath>
#include <string>
#include <thread>
#include <chrono>
#include <filesystem>

using namespace stv::memory;

STV_TEST(TemporalMemoryCorePhase2, TemporalFeatureCacheLRUAndCapacity) {
    TemporalFeatureCache::Config cfg;
    cfg.max_bytes = 2000;
    cfg.max_entries = 2; // Maximum 2 entries
    cfg.ttl_ms = 1000;
    TemporalFeatureCache tfc(cfg);

    FeatureCacheKey key1{"streamA", "sess1", "modelV1", "prep1", "route1", 640, 480, 1};
    FeatureCacheKey key2{"streamA", "sess1", "modelV1", "prep1", "route1", 640, 480, 2};
    FeatureCacheKey key3{"streamA", "sess1", "modelV1", "prep1", "route1", 640, 480, 3};

    auto p1 = std::make_shared<SimpleFeaturePayload>(500);
    auto p2 = std::make_shared<SimpleFeaturePayload>(500);
    auto p3 = std::make_shared<SimpleFeaturePayload>(500);

    ASSERT_TRUE(tfc.insert(key1, p1));
    ASSERT_TRUE(tfc.insert(key2, p2));
    ASSERT_EQ(tfc.entry_count(), 2);

    // Access key1 to make it most recently used (key2 becomes LRU)
    auto res1 = tfc.lookup(key1);
    ASSERT_EQ(static_cast<int>(res1.status), static_cast<int>(CacheStatus::Hit));

    // Insert key3 -> key2 must be evicted
    ASSERT_TRUE(tfc.insert(key3, p3));
    ASSERT_EQ(tfc.entry_count(), 2);

    auto res2 = tfc.lookup(key2);
    ASSERT_EQ(static_cast<int>(res2.status), static_cast<int>(CacheStatus::Miss));

    auto res3 = tfc.lookup(key3);
    ASSERT_EQ(static_cast<int>(res3.status), static_cast<int>(CacheStatus::Hit));

    res1 = tfc.lookup(key1);
    ASSERT_EQ(static_cast<int>(res1.status), static_cast<int>(CacheStatus::Hit));

    auto tel = tfc.telemetry();
    ASSERT_EQ(tel.hit, 3);
    ASSERT_EQ(tel.evictions, 1);
}

STV_TEST(TemporalMemoryCorePhase2, TemporalFeatureCacheTTLAndInvalidation) {
    TemporalFeatureCache::Config cfg;
    cfg.max_bytes = 10000;
    cfg.max_entries = 10;
    cfg.ttl_ms = 40; // 40 ms TTL
    TemporalFeatureCache tfc(cfg);

    FeatureCacheKey key{"streamB", "sess1", "modelV1", "prep1", "route1", 640, 480, 10};
    auto p = std::make_shared<SimpleFeaturePayload>(200);
    ASSERT_TRUE(tfc.insert(key, p));

    // Wait 60 ms to exceed TTL
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    auto res = tfc.lookup(key);
    ASSERT_EQ(static_cast<int>(res.status), static_cast<int>(CacheStatus::Invalidated));
    ASSERT_EQ(tfc.entry_count(), 0);

    // Invalidate stream
    ASSERT_TRUE(tfc.insert(key, p));
    tfc.invalidate_stream("streamB", "Camera disconnected");
    ASSERT_EQ(tfc.entry_count(), 0);
    ASSERT_TRUE(tfc.telemetry().invalidation >= 2);
}

STV_TEST(TemporalMemoryCorePhase2, MockTemporalReuseAdapterBehavior) {
    MockTemporalReuseAdapter adapter("model-alpha", true, 100'000'000LL); // 100 ms limit
    ASSERT_TRUE(adapter.supports_temporal_reuse());
    ASSERT_EQ(adapter.fingerprint(), "model-alpha");

    FrameContext f1{"cam0", "s1", 1, 1'000'000'000LL, 640, 480, "model-alpha", "p1"};
    FrameContext f2{"cam0", "s1", 2, 1'050'000'000LL, 640, 480, "model-alpha", "p1"}; // 50 ms later
    FrameContext f3{"cam0", "s1", 3, 1'200'000'000LL, 640, 480, "model-alpha", "p1"}; // 150 ms later (exceeds max_dt)
    FrameContext f4{"cam1", "s1", 4, 1'050'000'000LL, 640, 480, "model-alpha", "p1"}; // different stream

    ASSERT_TRUE(adapter.can_reuse(f1, f2));
    ASSERT_FALSE(adapter.can_reuse(f1, f3));
    ASSERT_FALSE(adapter.can_reuse(f1, f4));

    adapter.set_supports_reuse(false);
    ASSERT_FALSE(adapter.supports_temporal_reuse());
    ASSERT_FALSE(adapter.can_reuse(f1, f2));
}

STV_TEST(TemporalMemoryCorePhase2, TemporalStateCacheLifecycleAndVelocity) {
    StateCacheConfig cfg;
    cfg.min_hits_to_confirm = 2;
    cfg.max_missed_frames = 2;
    cfg.iou_match_threshold = 0.3;
    TemporalStateCache tsc(cfg);

    FrameContext f1{"cam0", "s1", 1, 1'000'000'000LL, 640, 480, "m1", "p1"};
    std::vector<Box2D> dets1 = {Box2D{100.0, 100.0, 50.0, 50.0}};

    tsc.begin_frame(f1);
    tsc.update(f1, dets1);

    ASSERT_EQ(tsc.active_track_count(), 1);
    auto tracks1 = tsc.get_all_tracks();
    ASSERT_EQ(tracks1.size(), 1);
    ASSERT_EQ(static_cast<int>(tracks1[0].status), static_cast<int>(TrackStatus::Tentative));

    // Frame 2: 100 ms later, box moved to x=110, y=100 (dx=10px, dt=0.1s -> vx=100 px/s)
    FrameContext f2{"cam0", "s1", 2, 1'100'000'000LL, 640, 480, "m1", "p1"};
    std::vector<Box2D> dets2 = {Box2D{110.0, 100.0, 50.0, 50.0}};

    tsc.begin_frame(f2);
    tsc.update(f2, dets2);

    auto tracks2 = tsc.get_all_tracks();
    ASSERT_EQ(tracks2.size(), 1);
    ASSERT_EQ(static_cast<int>(tracks2[0].status), static_cast<int>(TrackStatus::Confirmed));
    ASSERT_TRUE(tracks2[0].vx > 0.0);

    // Frame 3: no detections -> track becomes Lost
    FrameContext f3{"cam0", "s1", 3, 1'200'000'000LL, 640, 480, "m1", "p1"};
    tsc.begin_frame(f3);
    tsc.update(f3, {});
    ASSERT_EQ(tsc.lost_track_count(), 1);

    // Frame 4 & 5: still no detections -> track removed
    FrameContext f4{"cam0", "s1", 4, 1'300'000'000LL, 640, 480, "m1", "p1"};
    tsc.begin_frame(f4);
    tsc.update(f4, {});
    FrameContext f5{"cam0", "s1", 5, 1'400'000'000LL, 640, 480, "m1", "p1"};
    tsc.begin_frame(f5);
    tsc.update(f5, {});

    ASSERT_EQ(tsc.active_track_count(), 0);
    ASSERT_EQ(tsc.lost_track_count(), 0);
}

STV_TEST(TemporalMemoryCorePhase2, TemporalStateCacheAmbiguityMargin) {
    StateCacheConfig cfg;
    cfg.association_ambiguity_margin = 0.20; // Wide margin for sensitivity
    cfg.iou_match_threshold = 0.20;
    TemporalStateCache tsc(cfg);

    // Frame 1: create two tracks close to each other
    FrameContext f1{"cam0", "s1", 1, 1'000'000'000LL, 640, 480, "m1", "p1"};
    std::vector<Box2D> dets1 = {
        Box2D{100.0, 100.0, 50.0, 50.0},
        Box2D{105.0, 100.0, 50.0, 50.0}
    };
    tsc.begin_frame(f1);
    tsc.update(f1, dets1);

    // Frame 2: detection centered right between the two
    FrameContext f2{"cam0", "s1", 2, 1'033'000'000LL, 640, 480, "m1", "p1"};
    std::vector<Box2D> dets2 = {
        Box2D{102.5, 100.0, 50.0, 50.0}
    };
    tsc.begin_frame(f2);
    tsc.update(f2, dets2);

    ASSERT_TRUE(tsc.ambiguous_match_count() > 0);
}

STV_TEST(TemporalMemoryCorePhase2, SpatialEntityMemoryTransformAndCovariance) {
    SpatialMemoryConfig cfg;
    cfg.spatial_dist_threshold_m = 0.8;
    cfg.min_association_score = 0.5;

    // Simple mock transform provider: pure translation tx=1.0, ty=2.0, tz=3.0
    class MockTfProvider : public ITransformProvider {
    public:
        std::optional<Transform3D> lookup(
            const std::string& target_frame,
            const std::string& source_frame,
            std::int64_t timestamp_ns) const override {
            Transform3D tf;
            tf.target_frame = target_frame;
            tf.source_frame = source_frame;
            tf.matrix = {
                1.0, 0.0, 0.0, 1.0,
                0.0, 1.0, 0.0, 2.0,
                0.0, 0.0, 1.0, 3.0,
                0.0, 0.0, 0.0, 1.0
            };
            return tf;
        }
    };

    auto tf_prov = std::make_shared<MockTfProvider>();
    auto in_mem = std::make_shared<InMemoryPersistenceAdapter>();
    SpatialEntityMemory mem(cfg, in_mem, tf_prov);

    EntityObservation obs;
    obs.observation_id = "obs_001";
    obs.stream_id = "cam0";
    obs.track_id = "trk_1";
    obs.class_label = "rover";
    obs.detector_score = 0.95;

    Point3D p;
    p.x = 0.5;
    p.y = 0.2;
    p.z = 1.0;
    p.frame_id = "camera_optical_frame";
    p.timestamp_ns = 1'000'000LL;
    obs.position = p;

    mem.observe(obs);

    ASSERT_EQ(mem.entity_count(), 1);
    ASSERT_EQ(in_mem->size(), 1);

    auto stored = in_mem->load_all()[0];
    ASSERT_TRUE(stored.position.has_value());
    ASSERT_NEAR(stored.position->x, 1.5, 1e-4); // 0.5 + 1.0
    ASSERT_NEAR(stored.position->y, 2.2, 1e-4); // 0.2 + 2.0
    ASSERT_NEAR(stored.position->z, 4.0, 1e-4); // 1.0 + 3.0
    ASSERT_EQ(stored.position->frame_id, "map");
}

STV_TEST(TemporalMemoryCorePhase2, SpatialEntityMemoryAmbiguousRejection) {
    SpatialMemoryConfig cfg;
    cfg.spatial_dist_threshold_m = 0.5;
    cfg.ambiguity_margin = 0.20;
    cfg.min_association_score = 0.30;

    auto in_mem = std::make_shared<InMemoryPersistenceAdapter>();
    SpatialEntityMemory mem(cfg, in_mem);

    // Observation 1: spawn entity 1
    EntityObservation obs1;
    obs1.observation_id = "obs_1";
    obs1.stream_id = "cam0";
    obs1.track_id = "trk_1";
    obs1.class_label = "box";
    obs1.detector_score = 0.9;
    Point3D p1{0.0, 0.0, 2.0, "map", 1000};
    obs1.position = p1;
    mem.observe(obs1);

    // Observation 2: spawn entity 2 further away (0.8m > 0.5m threshold)
    EntityObservation obs2;
    obs2.observation_id = "obs_2";
    obs2.stream_id = "cam0";
    obs2.track_id = "trk_2";
    obs2.class_label = "box";
    obs2.detector_score = 0.9;
    Point3D p2{0.8, 0.0, 2.0, "map", 1000};
    obs2.position = p2;
    mem.observe(obs2);

    ASSERT_EQ(mem.entity_count(), 2);

    // Observation 3: positioned exactly halfway (0.4m from both entity 1 and 2)
    EntityObservation obs3;
    obs3.observation_id = "obs_3";
    obs3.stream_id = "cam0";
    obs3.track_id = "trk_3";
    obs3.class_label = "box";
    obs3.detector_score = 0.9;
    Point3D p3{0.4, 0.0, 2.0, "map", 1000};
    obs3.position = p3;
    mem.observe(obs3);

    ASSERT_TRUE(mem.ambiguous_association_count() > 0);
}

STV_TEST(TemporalMemoryCorePhase2, JsonlPersistenceAdapterAtomicWrite) {
    std::string test_path = "build/test_spatial_persist.jsonl";
    if (std::filesystem::exists(test_path)) {
        std::filesystem::remove(test_path);
    }

    JsonlPersistenceAdapter adapter(test_path);

    EntityObservation obs;
    obs.observation_id = "obs_101";
    obs.stream_id = "cam_front";
    obs.track_id = "trk_42";
    obs.entity_id = "ent_42";
    obs.class_label = "satellite";
    obs.detector_score = 0.88;
    obs.position = Point3D{1.2, 3.4, 5.6, "map", 1234567};
    obs.association_ambiguous = false;

    ASSERT_TRUE(adapter.write_observation(obs));
    ASSERT_TRUE(adapter.flush());

    auto loaded = adapter.load_all();
    ASSERT_EQ(loaded.size(), 1);
    ASSERT_EQ(loaded[0].observation_id, "obs_101");
    ASSERT_EQ(loaded[0].class_label, "satellite");
    ASSERT_TRUE(loaded[0].entity_id.has_value());
    ASSERT_EQ(*loaded[0].entity_id, "ent_42");

    std::filesystem::remove(test_path);
}

STV_TEST(TemporalMemoryCorePhase2, MemoryCoordinatorBudgetEnforcement) {
    MemoryBudgetConfig budget;
    budget.max_total_memory_mb = 1; // 1 MB ceiling
    budget.tfc_budget_mb = 1;

    MemoryCoordinator coord(budget);

    FrameContext frame{"cam0", "sess", 1, 1'000'000'000LL, 640, 480, "m1", "p1"};
    std::vector<Box2D> dets = {Box2D{50.0, 50.0, 30.0, 30.0}};

    coord.process_frame(frame, dets);

    auto tel = coord.telemetry();
    ASSERT_EQ(tel.stv_tsc_active_tracks, 1);

    // Insert payload larger than 1 MB into TFC
    FeatureCacheKey key{"cam0", "sess", "m1", "p1", "r1", 640, 480, 1};
    auto payload = std::make_shared<SimpleFeaturePayload>(1'500'000); // 1.5 MB
    // Should be rejected by TFC capacity or cleared by coordinator
    bool inserted = coord.tfc()->insert(key, payload);
    // If inserted, process_frame clears it because > 1MB
    if (inserted) {
        coord.process_frame(frame, dets);
    }

    auto final_tel = coord.telemetry();
    ASSERT_TRUE(final_tel.stv_total_memory_bytes <= 1'024 * 1024);
}
