#include "test_framework.hpp"
#include "stv/stream/session_manifest.hpp"
#include "stv/stream/stream_capturer.hpp"

#include <chrono>
#include <thread>
#include <vector>

using namespace stv::stream;
using namespace stv::vision;

STV_TEST(SpatialSessionPhase2, SourceCapabilityFlagsAndLifecycleStates) {
    const uint32_t live_caps = kSourceCapLiveCamera | kSourceCapRgbdDepth;
    ASSERT_TRUE((live_caps & kSourceCapLiveCamera) != 0);
    ASSERT_TRUE((live_caps & kSourceCapDeterministicReplay) == 0);

    const uint32_t replay_caps = kSourceCapDeterministicReplay | kSourceCapSeekable;
    ASSERT_TRUE((replay_caps & kSourceCapDeterministicReplay) != 0);
    ASSERT_TRUE((replay_caps & kSourceCapSeekable) != 0);
}

STV_TEST(SpatialSessionPhase2, SPAT_T006_StreamPacketAdapterDropAndGapAccounting) {
    StreamPacketAdapter adapter(SessionId{42}, StreamId{1}, CalibrationId{1, 1}, 30.0);
    ASSERT_EQ(static_cast<int>(adapter.telemetry().state), static_cast<int>(SessionLifecycleState::Running));

    StreamFrame f0{};
    f0.frame_id = 0;
    f0.timestamp_ms = 1000.0;
    f0.width = 640;
    f0.height = 480;
    f0.channels = 3;
    f0.data.resize(640 * 480 * 3, 128);

    FramePacketHeader h0{};
    auto st0 = adapter.ingest_frame(f0, h0);
    ASSERT_TRUE(st0.ok());
    ASSERT_EQ(h0.frame_key.sequence_id, 0ULL);
    ASSERT_EQ(h0.drop_count, 0U);
    ASSERT_EQ(adapter.telemetry().frames_captured, 1ULL);
    ASSERT_EQ(adapter.telemetry().frames_dropped, 0ULL);

    // Simulate 2 dropped frames: frame_id jumps from 0 to 3, and timestamp jumps by 100 ms (3x nominal 33.3 ms)
    StreamFrame f3{};
    f3.frame_id = 3;
    f3.timestamp_ms = 1100.0;
    f3.width = 640;
    f3.height = 480;
    f3.channels = 3;
    f3.data.resize(640 * 480 * 3, 128);

    FramePacketHeader h3{};
    auto st3 = adapter.ingest_frame(f3, h3);
    ASSERT_TRUE(st3.ok());
    ASSERT_EQ(h3.frame_key.sequence_id, 3ULL);
    ASSERT_EQ(h3.drop_count, 2U);
    ASSERT_EQ(adapter.telemetry().frames_captured, 2ULL);
    ASSERT_EQ(adapter.telemetry().frames_dropped, 2ULL);
    ASSERT_EQ(adapter.telemetry().timestamp_gaps_detected, 1ULL);

    // Non-monotonic timestamp must be rejected
    StreamFrame f_bad{};
    f_bad.frame_id = 4;
    f_bad.timestamp_ms = 1050.0; // backward in time
    f_bad.width = 640;
    f_bad.height = 480;
    f_bad.channels = 3;
    f_bad.data.resize(640 * 480 * 3, 128);

    FramePacketHeader h_bad{};
    auto st_bad = adapter.ingest_frame(f_bad, h_bad);
    ASSERT_TRUE(!st_bad.ok());

    adapter.mark_stopped_clean();
    ASSERT_EQ(static_cast<int>(adapter.telemetry().state), static_cast<int>(SessionLifecycleState::StoppedClean));
}

STV_TEST(SpatialSessionPhase2, SPAT_T022_StreamCapturerHardwareDisconnectAndCleanShutdown) {
    StreamConfig cfg{};
    cfg.source_uri = "synthetic://camera0";
    cfg.target_width = 160;
    cfg.target_height = 120;
    cfg.target_fps = 120.0;

    StreamCapturer capturer(cfg);
    ASSERT_TRUE(capturer.start().ok());
    ASSERT_TRUE(capturer.is_running());
    ASSERT_TRUE(!capturer.is_disconnected());

    std::this_thread::sleep_for(std::chrono::milliseconds(25));

    // Trigger simulated camera hardware disconnect (SPAT-T022)
    capturer.simulate_disconnect();
    ASSERT_TRUE(capturer.is_disconnected());

    // Producer loop must exit cleanly and stop() must join without deadlock
    capturer.stop();
    ASSERT_TRUE(!capturer.is_running());
    ASSERT_TRUE(capturer.is_disconnected());
}
