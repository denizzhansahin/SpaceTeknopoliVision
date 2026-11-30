// tests/cpp/test_temporal_tracker.cpp
#include "test_framework.hpp"
#include <stv/tracker/kalman_lapjv_tracker.hpp>
#include <stv/tracker/optical_flow_lk.hpp>
#include <cmath>
#include <vector>

using namespace stv::tracker;

STV_TEST(TemporalTracker, Kalman8DConstantVelocityConvergence) {
    KalmanFilter8D kf;
    // Initial box at (100, 100) with size (40, 40)
    kf.initiate(100.0f, 100.0f, 40.0f, 40.0f);

    const float true_vx = 5.0f;
    const float true_vy = 3.0f;

    float curr_x = 100.0f;
    float curr_y = 100.0f;

    // Simulate 8 successive frames
    for (int step = 0; step < 8; ++step) {
        kf.predict();
        curr_x += true_vx;
        curr_y += true_vy;

        // Measure Mahalanobis distance to ground truth
        float d_m = kf.squared_mahalanobis_distance(curr_x, curr_y, 40.0f, 40.0f);
        ASSERT_TRUE(d_m < KalmanFilter8D::kChi2Threshold95 * 3.0f);

        kf.update(curr_x, curr_y, 40.0f, 40.0f);
    }

    // After 8 updates, velocity estimates should converge close to (5, 3)
    const float est_vx = kf.x[4];
    const float est_vy = kf.x[5];

    ASSERT_NEAR(est_vx, true_vx, 0.5f);
    ASSERT_NEAR(est_vy, true_vy, 0.5f);
}

STV_TEST(TemporalTracker, TwoStageOcclusionRecoveryAndIDPreservation) {
    STVMeldedTracker tracker(0.45f, 0.15f, 30, 2);

    // Frame 1: High confidence detection
    std::vector<DetectionObservation> frame1 = {
        {200.0f, 200.0f, 50.0f, 50.0f, 0.90f, 1, {}}
    };
    auto tracks1 = tracker.step(frame1);

    // Frame 2: Confirmed track
    std::vector<DetectionObservation> frame2 = {
        {204.0f, 203.0f, 50.0f, 50.0f, 0.88f, 1, {}}
    };
    auto tracks2 = tracker.step(frame2);
    ASSERT_EQ(tracks2.size(), 1);
    const int64_t initial_id = tracks2[0].track_id;
    ASSERT_TRUE(initial_id > 0);

    // Frame 3: Severe occlusion, detection score plummets to 0.25 (Below high_thresh 0.45)
    std::vector<DetectionObservation> frame3 = {
        {208.0f, 206.0f, 50.0f, 50.0f, 0.25f, 1, {}}
    };
    auto tracks3 = tracker.step(frame3);

    // Stage 2 association must rescue the occluded track and preserve the exact same track_id!
    ASSERT_EQ(tracks3.size(), 1);
    ASSERT_EQ(tracks3[0].track_id, initial_id);
}

STV_TEST(TemporalTracker, LucasKanadeOpticalFlowSubpixelShift) {
    constexpr int32_t width = 64;
    constexpr int32_t height = 64;
    std::vector<float> prev_gray(width * height, 0.2f);
    std::vector<float> curr_gray(width * height, 0.2f);

    // Add textured 2D Gaussian spot at center (32, 32)
    const float shift_x = 2.0f;
    const float shift_y = 1.0f;

    for (int32_t y = 10; y < height - 10; ++y) {
        for (int32_t x = 10; x < width - 10; ++x) {
            const float dx1 = static_cast<float>(x - 32);
            const float dy1 = static_cast<float>(y - 32);
            prev_gray[y * width + x] = 0.2f + 0.6f * std::exp(-(dx1 * dx1 + dy1 * dy1) / 36.0f);

            const float dx2 = static_cast<float>(x) - (32.0f + shift_x);
            const float dy2 = static_cast<float>(y) - (32.0f + shift_y);
            curr_gray[y * width + x] = 0.2f + 0.6f * std::exp(-(dx2 * dx2 + dy2 * dy2) / 36.0f);
        }
    }

    // Compute optical flow at center point (32, 32)
    FlowVector2D flow = SparseOpticalFlowLK::compute_point_flow(
        prev_gray.data(), curr_gray.data(), width, height, 32.0f, 32.0f, 5, 5
    );

    ASSERT_TRUE(flow.valid);
    ASSERT_NEAR(flow.vx, shift_x, 0.35f);
    ASSERT_NEAR(flow.vy, shift_y, 0.35f);

    // Test box propagation
    float box_xc = 32.0f, box_yc = 32.0f;
    SparseOpticalFlowLK::propagate_box(
        prev_gray.data(), curr_gray.data(), width, height, box_xc, box_yc, 0.0f, 0.0f
    );
    ASSERT_NEAR(box_xc, 32.0f + shift_x, 0.35f);
    ASSERT_NEAR(box_yc, 32.0f + shift_y, 0.35f);
}
