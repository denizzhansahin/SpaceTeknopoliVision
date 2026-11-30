#include "test_framework.hpp"
#include "stv/slam/visual_odometry.hpp"
#include <vector>
#include <cmath>

namespace {

// Helper to generate a textured checkerboard image
std::vector<uint8_t> make_textured_image(uint32_t w, uint32_t h, uint32_t block_size = 8) {
    std::vector<uint8_t> img(w * h, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            bool white = ((x / block_size) % 2) ^ ((y / block_size) % 2);
            img[y * w + x] = white ? 240 : 15;
        }
    }
    return img;
}

// Helper to generate a uniform/blank textureless image (SPAT-T013)
std::vector<uint8_t> make_textureless_image(uint32_t w, uint32_t h, uint8_t fill_val = 128) {
    return std::vector<uint8_t>(w * h, fill_val);
}

// Helper to generate uniform depth buffer (e.g. 1.5 meters plane)
std::vector<float> make_depth_buffer(uint32_t w, uint32_t h, float depth_m = 1.5f) {
    return std::vector<float>(w * h, depth_m);
}

} // namespace

STV_TEST(SpatialVOPhase7, SPAT_T013_TexturelessWallPoseLoss) {
    // SPAT-T013: Camera encounters textureless wall -> map integration paused, status LOST/DEGRADED
    stv::slam::VOConfig config;
    config.textureless_gradient_variance_thresh = 5.0f;
    stv::slam::VisualOdometry vo(config);

    const uint32_t w = 64;
    const uint32_t h = 64;
    stv::geometry3d::PinholeIntrinsics K{50.0f, 50.0f, 32.0f, 32.0f};

    // 1. Initial textured frame initializes tracking
    auto text_img = make_textured_image(w, h, 8);
    auto depth_buf = make_depth_buffer(w, h, 2.0f);
    stv::vision::FrameKey fk0{{1}, {1}, 0, 1000000};

    auto res0 = vo.process_frame(text_img.data(), depth_buf.data(), w, h, fk0, K);
    ASSERT_EQ(static_cast<int>(res0.pose_estimate.tracking_status), static_cast<int>(stv::vision::TrackingStatus::Tracking));
    ASSERT_TRUE(res0.pose_estimate.is_usable_for_mapping());
    ASSERT_TRUE(res0.gradient_variance > config.textureless_gradient_variance_thresh);

    // 2. Next frame: Camera faces a completely textureless wall (all pixels = 128)
    auto blank_img = make_textureless_image(w, h, 128);
    stv::vision::FrameKey fk1{{1}, {1}, 1, 2000000};

    auto res1 = vo.process_frame(blank_img.data(), depth_buf.data(), w, h, fk1, K);

    // Map integration MUST be paused
    ASSERT_FALSE(res1.pose_estimate.is_usable_for_mapping());
    // Status must be DEGRADED or LOST
    bool is_lost_or_degraded = (res1.pose_estimate.tracking_status == stv::vision::TrackingStatus::Degraded ||
                                res1.pose_estimate.tracking_status == stv::vision::TrackingStatus::Lost);
    ASSERT_TRUE(is_lost_or_degraded);
    ASSERT_TRUE(res1.gradient_variance < config.textureless_gradient_variance_thresh);

    // 3. Consecutive blank frame transitions to fully LOST
    stv::vision::FrameKey fk2{{1}, {1}, 2, 3000000};
    auto res2 = vo.process_frame(blank_img.data(), depth_buf.data(), w, h, fk2, K);
    ASSERT_EQ(static_cast<int>(res2.pose_estimate.tracking_status), static_cast<int>(stv::vision::TrackingStatus::Lost));
    ASSERT_FALSE(res2.pose_estimate.is_usable_for_mapping());
}

STV_TEST(SpatialVOPhase7, MetricScaleRGBDVsMonocular) {
    stv::slam::VisualOdometry vo;
    const uint32_t w = 64;
    const uint32_t h = 64;
    stv::geometry3d::PinholeIntrinsics K{50.0f, 50.0f, 32.0f, 32.0f};
    auto text_img = make_textured_image(w, h, 8);
    auto depth_buf = make_depth_buffer(w, h, 2.0f);

    // RGB-D: depth provided -> MetricConfirmed
    stv::vision::FrameKey fk_depth{{1}, {1}, 0, 1000};
    auto res_depth = vo.process_frame(text_img.data(), depth_buf.data(), w, h, fk_depth, K);
    ASSERT_EQ(static_cast<int>(res_depth.pose_estimate.scale_status), static_cast<int>(stv::vision::ScaleStatus::MetricConfirmed));

    // Monocular: depth nullptr -> RelativeUnscaled
    vo.reset();
    stv::vision::FrameKey fk_mono{{1}, {1}, 0, 1000};
    auto res_mono = vo.process_frame(text_img.data(), nullptr, w, h, fk_mono, K);
    ASSERT_EQ(static_cast<int>(res_mono.pose_estimate.scale_status), static_cast<int>(stv::vision::ScaleStatus::RelativeUnscaled));
}

STV_TEST(SpatialVOPhase7, KeyframeSelectionOnInitialization) {
    stv::slam::VisualOdometry vo;
    const uint32_t w = 64;
    const uint32_t h = 64;
    stv::geometry3d::PinholeIntrinsics K{50.0f, 50.0f, 32.0f, 32.0f};
    auto text_img = make_textured_image(w, h, 8);
    auto depth_buf = make_depth_buffer(w, h, 2.0f);

    stv::vision::FrameKey fk0{{1}, {1}, 0, 1000};
    auto res = vo.process_frame(text_img.data(), depth_buf.data(), w, h, fk0, K);

    ASSERT_TRUE(res.is_keyframe);
    ASSERT_EQ(vo.keyframes().size(), 1u);
    ASSERT_EQ(vo.keyframes()[0].keyframe_id, 1u);
}

STV_TEST(SpatialVOPhase7, GradientVarianceSensitivity) {
    const uint32_t w = 64;
    const uint32_t h = 64;

    auto high_texture = make_textured_image(w, h, 4);
    auto blank = make_textureless_image(w, h, 100);

    float var_high = stv::slam::VisualOdometry::compute_gradient_variance(high_texture.data(), w, h);
    float var_blank = stv::slam::VisualOdometry::compute_gradient_variance(blank.data(), w, h);

    ASSERT_TRUE(var_high > 10.0f);
    ASSERT_NEAR(var_blank, 0.0f, 1e-4);
}
