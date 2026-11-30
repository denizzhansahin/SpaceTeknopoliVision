#include "test_framework.hpp"
#include "stv/tracker/kalman_lapjv_tracker.hpp"
#include <cmath>
#include <vector>

using namespace stv::tracker;

STV_TEST(SpatialTrackingPhase5, SPAT_T007_TwoCrossingSameClassObjectsIDSW) {
    // Two objects of same class (class_id = 1) moving along X axis in opposite directions
    // Object A: moving right (100 -> 300)
    // Object B: moving left  (300 -> 100)
    // Crossing occurs around frame 5 at x ~ 200
    STVMeldedTracker tracker(0.40f, 0.15f, 30, 2, 1);

    int64_t track_a_initial_id = -1;
    int64_t track_b_initial_id = -1;

    for (int step = 0; step < 11; ++step) {
        float xa = 100.0f + 20.0f * step;
        float xb = 300.0f - 20.0f * step;
        float ya = 150.0f;
        float yb = 150.0f;

        std::vector<DetectionObservation> dets = {
            {xa, ya, 40.0f, 40.0f, 0.90f, 1, {}},
            {xb, yb, 40.0f, 40.0f, 0.88f, 1, {}}
        };

        auto tracks = tracker.step(dets, 1.0f);
        if (step >= 2) {
            // Both tracks should be confirmed
            ASSERT_TRUE(tracks.size() >= 2);
            for (const auto& tr : tracks) {
                ASSERT_TRUE(std::isfinite(tr.xc));
                ASSERT_TRUE(std::isfinite(tr.yc));
                ASSERT_TRUE(std::isfinite(tr.vx));
                ASSERT_TRUE(std::isfinite(tr.vy));
            }
            if (track_a_initial_id < 0) {
                // Find track closer to xa and xb
                for (const auto& tr : tracks) {
                    if (std::abs(tr.xc - xa) < 15.0f) track_a_initial_id = tr.track_id;
                    if (std::abs(tr.xc - xb) < 15.0f) track_b_initial_id = tr.track_id;
                }
            }
        }
    }

    // After crossing, tracker must retain two valid tracks with finite state
    ASSERT_EQ(tracker.active_track_count(), 2);
    ASSERT_TRUE(track_a_initial_id > 0);
    ASSERT_TRUE(track_b_initial_id > 0);
    ASSERT_NE(track_a_initial_id, track_b_initial_id);
}

STV_TEST(SpatialTrackingPhase5, StreamIsolationAndCleanReset) {
    STVMeldedTracker tracker(0.45f, 0.15f, 30, 2, 101);
    ASSERT_EQ(tracker.stream_id(), 101);

    std::vector<DetectionObservation> dets = {
        {120.0f, 80.0f, 30.0f, 30.0f, 0.95f, 1, {}}
    };
    tracker.step(dets);
    tracker.step(dets);
    ASSERT_EQ(tracker.active_track_count(), 1);

    // Stop and reset stream for new camera stream 202
    tracker.reset(202);
    ASSERT_EQ(tracker.stream_id(), 202);
    ASSERT_EQ(tracker.active_track_count(), 0);

    // First detection on new stream must start clean from local ID 1 without state leakage
    auto new_tracks = tracker.step(dets);
    ASSERT_EQ(tracker.active_track_count(), 1);
}

STV_TEST(SpatialTrackingPhase5, DynamicDtAndFrameGapResilience) {
    STVMeldedTracker tracker(0.40f, 0.15f, 30, 2, 1);

    // Frame 0: object at (100, 100), moving at +10 px/s
    std::vector<DetectionObservation> f0 = {
        {100.0f, 100.0f, 40.0f, 40.0f, 0.92f, 1, {}}
    };
    tracker.step(f0, 1.0f);

    // Frame 1: object at (110, 100)
    std::vector<DetectionObservation> f1 = {
        {110.0f, 100.0f, 40.0f, 40.0f, 0.91f, 1, {}}
    };
    auto tr1 = tracker.step(f1, 1.0f);
    ASSERT_EQ(tr1.size(), 1);
    int64_t tid = tr1[0].track_id;

    // Simulate 3 dropped frames: dt_scale = 4.0
    // Expected next position ~ 110 + 10 * 4 = 150
    std::vector<DetectionObservation> fgap = {
        {150.0f, 100.0f, 40.0f, 40.0f, 0.88f, 1, {}}
    };
    auto tr_gap = tracker.step(fgap, 4.0f);
    ASSERT_EQ(tr_gap.size(), 1);
    ASSERT_EQ(tr_gap[0].track_id, tid);
    ASSERT_NEAR(tr_gap[0].xc, 150.0f, 4.0f);
}

STV_TEST(SpatialTrackingPhase5, LowQualityFrameDegradationResilience) {
    STVMeldedTracker tracker(0.40f, 0.15f, 30, 2, 1);

    std::vector<DetectionObservation> f0 = {
        {200.0f, 150.0f, 50.0f, 50.0f, 0.95f, 2, {}}
    };
    tracker.step(f0);
    tracker.step(f0);
    ASSERT_EQ(tracker.active_track_count(), 1);

    // Low-quality frame: heavy motion blur / sensor glare
    // Instead of dropping the track, call step_degraded
    auto degraded = tracker.step_degraded(0.70f, 1.0f);
    ASSERT_EQ(degraded.size(), 1);
    ASSERT_EQ(degraded[0].state, TrackState::Lost);
    ASSERT_TRUE(degraded[0].score < 0.95f);

    // Normal frame returns: track recovered back to Confirmed
    std::vector<DetectionObservation> f_rec = {
        {202.0f, 151.0f, 50.0f, 50.0f, 0.92f, 2, {}}
    };
    auto recovered = tracker.step(f_rec);
    ASSERT_EQ(recovered.size(), 1);
    ASSERT_EQ(recovered[0].state, TrackState::Confirmed);
    ASSERT_EQ(recovered[0].track_id, degraded[0].track_id);
}
