// tests/cpp/test_temporal_memory_contracts_phase1.cpp
#include "test_framework.hpp"
#include "stv/memory/temporal_memory_contracts.hpp"

#include <cmath>
#include <string>

using namespace stv::memory;

STV_TEST(TemporalMemoryContractsPhase1, FrameContextValidation) {
    FrameContext fc;
    fc.stream_id = "cam_front_0";
    fc.session_id = "sess_001";
    fc.sequence = 42;
    fc.timestamp_ns = 1700000000000000ULL;
    fc.width = 640;
    fc.height = 480;
    fc.model_fingerprint = "stv-nano-v1";
    fc.preprocess_fingerprint = "letterbox-rgb8";

    ASSERT_TRUE(fc.is_valid());
    ASSERT_EQ(fc.width, 640);
    ASSERT_EQ(fc.height, 480);
    ASSERT_EQ(fc.sequence, 42);

    FrameContext invalid_fc;
    invalid_fc.stream_id = ""; // Empty stream id makes it invalid
    ASSERT_FALSE(invalid_fc.is_valid());
}

STV_TEST(TemporalMemoryContractsPhase1, Box2DAreaAndIoU) {
    Box2D boxA{10.0, 10.0, 20.0, 20.0}; // Area = 400
    Box2D boxB{10.0, 10.0, 20.0, 20.0}; // Identical -> IoU = 1.0
    Box2D boxC{50.0, 50.0, 20.0, 20.0}; // Disjoint -> IoU = 0.0
    Box2D boxD{20.0, 10.0, 20.0, 20.0}; // Overlaps by [20, 10, 10, 20] -> Area = 200

    ASSERT_NEAR(boxA.area(), 400.0, 1e-5);
    ASSERT_NEAR(boxA.iou(boxB), 1.0, 1e-5);
    ASSERT_NEAR(boxA.iou(boxC), 0.0, 1e-5);

    // Union = 400 + 400 - 200 = 600, Intersection = 200 -> IoU = 200/600 = 1/3
    ASSERT_NEAR(boxA.iou(boxD), 1.0 / 3.0, 1e-4);
}

STV_TEST(TemporalMemoryContractsPhase1, Transform3DHomogeneousMapping) {
    Transform3D tf;
    tf.target_frame = "map";
    tf.source_frame = "camera_optical";
    tf.timestamp_ns = 1000;
    // Pure translation: tx = 2.0, ty = 3.0, tz = 1.0
    tf.matrix = {
        1.0, 0.0, 0.0, 2.0,
        0.0, 1.0, 0.0, 3.0,
        0.0, 0.0, 1.0, 1.0,
        0.0, 0.0, 0.0, 1.0
    };

    Point3D p_in{1.0, 1.0, 1.0, "camera_optical", 1000, {0.0}};
    Point3D p_out = tf.transform(p_in);

    ASSERT_EQ(p_out.frame_id, "map");
    ASSERT_NEAR(p_out.x, 3.0, 1e-5);
    ASSERT_NEAR(p_out.y, 4.0, 1e-5);
    ASSERT_NEAR(p_out.z, 2.0, 1e-5);
}

STV_TEST(TemporalMemoryContractsPhase1, CacheTelemetryHitRatio) {
    CacheTelemetry tel;
    tel.hit = 70;
    tel.miss = 30;
    tel.invalidation = 5;
    tel.unsupported = 2;
    tel.evictions = 1;
    tel.estimated_bytes = 1024 * 1024 * 8; // 8 MB

    ASSERT_NEAR(tel.hit_ratio(), 0.70, 1e-4);
}

// Mock Adapter for testing unsupported fallback behavior
class MockUnsupportedAdapter : public ITemporalReuseAdapter {
public:
    [[nodiscard]] std::string fingerprint() const override {
        return "mock_unsupported_v1";
    }
    [[nodiscard]] bool supports_temporal_reuse() const noexcept override {
        return false; // Safely forces fallback
    }
    [[nodiscard]] bool can_reuse(const FrameContext&, const FrameContext&) const override {
        return false;
    }
};

STV_TEST(TemporalMemoryContractsPhase1, UnsupportedAdapterFallbackContract) {
    MockUnsupportedAdapter adapter;
    ASSERT_EQ(adapter.fingerprint(), "mock_unsupported_v1");
    ASSERT_FALSE(adapter.supports_temporal_reuse());

    FrameContext prev, curr;
    prev.stream_id = "s1";
    curr.stream_id = "s1";
    ASSERT_FALSE(adapter.can_reuse(prev, curr));
}

STV_TEST(TemporalMemoryContractsPhase1, EntityObservationContract) {
    EntityObservation obs;
    obs.observation_id = "obs_001";
    obs.stream_id = "cam_0";
    obs.track_id = "track_12";
    obs.entity_id = std::nullopt; // Not yet linked to persistent entity
    obs.class_label = "drone";
    obs.detector_score = 0.89;
    obs.association_ambiguous = true; // Margin threshold not met

    ASSERT_EQ(obs.class_label, "drone");
    ASSERT_TRUE(obs.association_ambiguous);
    ASSERT_FALSE(obs.entity_id.has_value());
}
