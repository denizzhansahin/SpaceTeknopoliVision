#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

using namespace stv::cv;

// 1. Farneback: Two identical images must yield near-zero flow field without NaNs
STV_TEST(STVFarneback, StaticImageZeroFlow) {
    const int32_t width = 64;
    const int32_t height = 64;
    std::vector<uint8_t> img(width * height);

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            img[y * width + x] = static_cast<uint8_t>(128 + 60 * std::sin(0.4 * x) * std::cos(0.4 * y));
        }
    }

    FarnebackParams params;
    params.levels = 2;
    params.iterations = 3;
    params.winsize = 13;

    DenseFlowResult res = FarnebackOpticalFlow::calc(img.data(), img.data(), width, height, params);

    ASSERT_EQ(res.width, width);
    ASSERT_EQ(res.height, height);
    ASSERT_EQ(res.flow_u.size(), static_cast<size_t>(width * height));

    float max_u = 0.0f;
    float max_v = 0.0f;
    for (size_t i = 0; i < res.flow_u.size(); ++i) {
        ASSERT_FALSE(std::isnan(res.flow_u[i]));
        ASSERT_FALSE(std::isnan(res.flow_v[i]));
        max_u = std::max(max_u, std::abs(res.flow_u[i]));
        max_v = std::max(max_v, std::abs(res.flow_v[i]));
    }

    // On identical static frames, max flow should be very close to zero
    ASSERT_TRUE(max_u < 0.15f);
    ASSERT_TRUE(max_v < 0.15f);
}

// 2. Farneback: Synthetic uniform translation and End-Point Error (EPE) accuracy
STV_TEST(STVFarneback, SyntheticTranslationEPE) {
    const int32_t width = 64;
    const int32_t height = 64;
    std::vector<uint8_t> img1(width * height);
    std::vector<uint8_t> img2(width * height);

    const float true_u = 2.0f;
    const float true_v = 1.0f;

    auto synth_val = [](float x, float y) -> uint8_t {
        const double v = 128.0 + 80.0 * std::sin(0.25 * x) * std::cos(0.25 * y);
        return static_cast<uint8_t>(std::max(0.0, std::min(255.0, v)));
    };

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            img1[y * width + x] = synth_val(static_cast<float>(x), static_cast<float>(y));
            img2[y * width + x] = synth_val(static_cast<float>(x) - true_u, static_cast<float>(y) - true_v);
        }
    }

    FarnebackParams params;
    params.levels = 2;
    params.iterations = 5;
    params.winsize = 15;

    DenseFlowResult res = FarnebackOpticalFlow::calc(img1.data(), img2.data(), width, height, params);

    // Evaluate in interior region to avoid boundary padding effects
    double sum_epe = 0.0;
    int32_t count = 0;
    for (int32_t y = 16; y < 48; ++y) {
        for (int32_t x = 16; x < 48; ++x) {
            Point2f f = res.at(x, y);
            const float du = f.x - true_u;
            const float dv = f.y - true_v;
            sum_epe += std::sqrt(du * du + dv * dv);
            count++;
        }
    }

    const double mean_epe = sum_epe / std::max(1, count);
    // Interior EPE should be reasonably small for smooth translation
    ASSERT_TRUE(mean_epe < 1.0);
}

// 3. Farneback: Multi-scale pyramid coarse-to-fine large motion
STV_TEST(STVFarneback, PyramidMultiScaleLargeMotion) {
    const int32_t width = 80;
    const int32_t height = 80;
    std::vector<uint8_t> img1(width * height);
    std::vector<uint8_t> img2(width * height);

    const float true_u = 4.0f;


    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const double v1 = 128.0 + 70.0 * std::sin(0.15 * x) * std::cos(0.15 * y);
            const double v2 = 128.0 + 70.0 * std::sin(0.15 * (x - true_u)) * std::cos(0.15 * y);
            img1[y * width + x] = static_cast<uint8_t>(v1);
            img2[y * width + x] = static_cast<uint8_t>(v2);
        }
    }

    FarnebackParams params;
    params.levels = 3;
    params.iterations = 4;
    params.winsize = 15;

    DenseFlowResult res = FarnebackOpticalFlow::calc(img1.data(), img2.data(), width, height, params);

    // Verify positive horizontal flow dominates
    double avg_u = 0.0;
    int32_t cnt = 0;
    for (int32_t y = 20; y < 60; ++y) {
        for (int32_t x = 20; x < 60; ++x) {
            avg_u += res.at(x, y).x;
            cnt++;
        }
    }
    avg_u /= std::max(1, cnt);
    ASSERT_TRUE(avg_u > 2.0); // Coarse-to-fine successfully recovered large motion
}

// 4. Farneback: Degenerate flat field safety (all zero / all constant)
STV_TEST(STVFarneback, DegenerateFlatFieldSafety) {
    const int32_t width = 32;
    const int32_t height = 32;
    std::vector<uint8_t> flat1(width * height, 200);
    std::vector<uint8_t> flat2(width * height, 200);

    DenseFlowResult res = FarnebackOpticalFlow::calc(flat1.data(), flat2.data(), width, height);

    for (size_t i = 0; i < res.flow_u.size(); ++i) {
        ASSERT_FALSE(std::isnan(res.flow_u[i]));
        ASSERT_FALSE(std::isnan(res.flow_v[i]));
        ASSERT_NEAR(res.flow_u[i], 0.0f, 1e-4f);
        ASSERT_NEAR(res.flow_v[i], 0.0f, 1e-4f);
        ASSERT_NEAR(res.confidence[i], 0.0f, 1e-4f);
    }
}

// 5. MeanShift: Target translation convergence towards center of mass
STV_TEST(STVMeanShift, TargetTranslationConvergence) {
    const int32_t width = 64;
    const int32_t height = 64;
    std::vector<float> prob_map(width * height, 0.0f);

    // Place high probability mass centered around (42, 42)
    const float blob_cx = 42.0f;
    const float blob_cy = 42.0f;
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const float dx = static_cast<float>(x) - blob_cx;
            const float dy = static_cast<float>(y) - blob_cy;
            prob_map[y * width + x] = std::exp(-(dx * dx + dy * dy) / 32.0f);
        }
    }

    // Initial search window placed at offset (32, 32)
    TrackerRect window(22, 22, 20, 20); // Center at (32, 32)
    const int32_t iters = run_mean_shift(prob_map.data(), width, height, window, 20, 0.5f);

    ASSERT_TRUE(iters > 0);
    const float final_cx = window.x + window.width * 0.5f;
    const float final_cy = window.y + window.height * 0.5f;

    // Center should have converged near (42, 42)
    ASSERT_NEAR(final_cx, blob_cx, 1.5f);
    ASSERT_NEAR(final_cy, blob_cy, 1.5f);
}

// 6. CamShift: Scale and orientation adaptation for an oriented ellipse
STV_TEST(STVCamShift, ScaleAndOrientationAdaptation) {
    const int32_t width = 80;
    const int32_t height = 80;
    std::vector<float> prob_map(width * height, 0.0f);

    const float center_x = 40.0f;
    const float center_y = 40.0f;

    // Create an elongated Gaussian blob along vertical axis (major height > minor width)
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const float dx = static_cast<float>(x) - center_x;
            const float dy = static_cast<float>(y) - center_y;
            prob_map[y * width + x] = std::exp(-(dx * dx / 25.0f + dy * dy / 144.0f));
        }
    }

    TrackerRect window(30, 30, 20, 20);
    RotatedRect box = run_cam_shift(prob_map.data(), width, height, window, 25, 0.5f);

    ASSERT_NEAR(box.center.x, center_x, 1.5f);
    ASSERT_NEAR(box.center.y, center_y, 1.5f);
    // Vertical elongation: height (major) should exceed width (minor)
    ASSERT_TRUE(box.height > box.width);
    ASSERT_TRUE(box.height > 10.0f);
}

// 7. CamShift: Zero mass occlusion handling without crash or NaN
STV_TEST(STVCamShift, ZeroMomentOcclusionHandling) {
    const int32_t width = 50;
    const int32_t height = 50;
    std::vector<float> zero_prob(width * height, 0.0f);

    TrackerRect window(10, 10, 20, 20);
    RotatedRect box = run_cam_shift(zero_prob.data(), width, height, window, 10, 0.5f);

    ASSERT_FALSE(std::isnan(box.center.x));
    ASSERT_FALSE(std::isnan(box.center.y));
    ASSERT_FALSE(std::isnan(box.width));
    ASSERT_FALSE(std::isnan(box.height));
}

// 8. ColorHistogramTracker: Multi-frame tracking loop and confidence test
STV_TEST(STVCamShift, MultiFrameTrackingAndConfidence) {
    const int32_t width = 60;
    const int32_t height = 60;
    const int32_t channels = 3;

    // Frame 1: Bright red square at (15, 15) of size 12x12
    std::vector<uint8_t> frame1(width * height * channels, 0);
    for (int32_t y = 15; y < 27; ++y) {
        for (int32_t x = 15; x < 27; ++x) {
            const size_t idx = (y * width + x) * channels;
            frame1[idx + 0] = 255; // Red
            frame1[idx + 1] = 0;
            frame1[idx + 2] = 0;
        }
    }

    ColorHistogramTracker tracker;
    TrackerRect init_roi(15, 15, 12, 12);
    bool init_ok = tracker.init(frame1.data(), width, height, channels, init_roi);
    ASSERT_TRUE(init_ok);

    // Frame 2: Square translated to (25, 20)
    std::vector<uint8_t> frame2(width * height * channels, 0);
    for (int32_t y = 20; y < 32; ++y) {
        for (int32_t x = 25; x < 37; ++x) {
            const size_t idx = (y * width + x) * channels;
            frame2[idx + 0] = 255;
            frame2[idx + 1] = 0;
            frame2[idx + 2] = 0;
        }
    }

    TrackingResult res = tracker.update(frame2.data(), width, height, channels);
    ASSERT_TRUE(res.tracked);
    ASSERT_TRUE(res.confidence > 0.6f);

    // Centroid should have moved towards (31, 26)
    ASSERT_NEAR(res.box.center.x, 31.0f, 3.0f);
    ASSERT_NEAR(res.box.center.y, 26.0f, 3.0f);

    // Frame 3: Target completely occluded (all black)
    std::vector<uint8_t> frame3_black(width * height * channels, 0);
    TrackingResult occluded_res = tracker.update(frame3_black.data(), width, height, channels);
    ASSERT_FALSE(occluded_res.tracked);
    ASSERT_TRUE(occluded_res.confidence < 0.2f);
}
