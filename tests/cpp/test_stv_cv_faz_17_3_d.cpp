#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

using namespace stv::cv;

// 1. MOG2: Static Background Convergence
STV_TEST(STVMOG2, StaticBackgroundConvergence) {
    const int32_t width = 64;
    const int32_t height = 64;
    const int32_t channels = 3;
    std::vector<uint8_t> frame(width * height * channels);

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            frame[(y * width + x) * channels + 0] = 50;
            frame[(y * width + x) * channels + 1] = 100;
            frame[(y * width + x) * channels + 2] = 150;
        }
    }

    Mog2Params params;
    params.history = 100;
    params.var_threshold = 16.0f;
    Mog2BackgroundSubtractor mog(params);

    std::vector<uint8_t> mask(width * height, 0);
    ImageView<const uint8_t> frame_view(frame.data(), width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, 1);

    // Warm up model with static frames
    for (int32_t f = 0; f < 8; ++f) {
        mog.apply(frame_view, mask_view);
    }

    // After convergence, foreground mask should be completely 0
    int32_t fg_count = 0;
    for (int32_t i = 0; i < width * height; ++i) {
        if (mask[i] != 0) ++fg_count;
    }
    ASSERT_EQ(fg_count, 0);

    // Reconstruct background image and verify photometric values
    std::vector<uint8_t> bg_img(width * height * channels, 0);
    ImageView<uint8_t> bg_view(bg_img.data(), width, height, channels);
    mog.get_background_image(bg_view);

    const int32_t center_idx = (32 * width + 32) * channels;
    ASSERT_NEAR(static_cast<float>(bg_img[center_idx + 0]), 50.0f, 2.0f);
    ASSERT_NEAR(static_cast<float>(bg_img[center_idx + 1]), 100.0f, 2.0f);
    ASSERT_NEAR(static_cast<float>(bg_img[center_idx + 2]), 150.0f, 2.0f);
}

// 2. MOG2: Moving Rectangle Detection
STV_TEST(STVMOG2, MovingRectangleDetection) {
    const int32_t width = 64;
    const int32_t height = 64;
    const int32_t channels = 1;
    std::vector<uint8_t> frame(width * height, 40);

    Mog2Params params;
    params.history = 50;
    Mog2BackgroundSubtractor mog(params);

    std::vector<uint8_t> mask(width * height, 0);
    ImageView<const uint8_t> frame_view(frame.data(), width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, channels);

    // Train on static background for 6 frames
    for (int32_t f = 0; f < 6; ++f) {
        mog.apply(frame_view, mask_view);
    }

    // Introduce moving bright rectangle in [15..25] x [15..25]
    for (int32_t y = 15; y <= 25; ++y) {
        for (int32_t x = 15; x <= 25; ++x) {
            frame[y * width + x] = 220;
        }
    }

    mog.apply(frame_view, mask_view);

    // Inside rectangle must be foreground (255)
    for (int32_t y = 16; y <= 24; ++y) {
        for (int32_t x = 16; x <= 24; ++x) {
            ASSERT_EQ(mask[y * width + x], 255);
        }
    }

    // Outside rectangle must remain background (0)
    ASSERT_EQ(mask[0 * width + 0], 0);
    ASSERT_EQ(mask[50 * width + 50], 0);
}

// 3. MOG2: Shadow Detection
STV_TEST(STVMOG2, ShadowDetection) {
    const int32_t width = 64;
    const int32_t height = 64;
    const int32_t channels = 1;
    std::vector<uint8_t> frame(width * height, 180);

    Mog2Params params;
    params.history = 50;
    params.var_init = 25.0f;
    params.detect_shadows = true;
    params.shadow_value = 127;
    params.shadow_ratio_min = 0.5f;
    params.shadow_ratio_max = 0.85f;
    Mog2BackgroundSubtractor mog(params);

    std::vector<uint8_t> mask(width * height, 0);
    ImageView<const uint8_t> frame_view(frame.data(), width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, channels);

    for (int32_t f = 0; f < 20; ++f) {
        mog.apply(frame_view, mask_view);
    }

    // Frame with shadow region: 180 * 0.7 = 126 in [10..20] x [10..20]
    // And an unshadowed foreground region in [40..50] x [40..50] with value 20
    for (int32_t y = 10; y <= 20; ++y) {
        for (int32_t x = 10; x <= 20; ++x) {
            frame[y * width + x] = 126;
        }
    }
    for (int32_t y = 40; y <= 50; ++y) {
        for (int32_t x = 40; x <= 50; ++x) {
            frame[y * width + x] = 20;
        }
    }

    mog.apply(frame_view, mask_view);

    // Shadow region should be labeled 127
    ASSERT_EQ(mask[15 * width + 15], 127);

    // Foreground region (ratio 20 / 180 = 0.11 < 0.5) should be labeled 255
    ASSERT_EQ(mask[45 * width + 45], 255);

    // Static unperturbed area remains 0
    ASSERT_EQ(mask[0 * width + 0], 0);
}

// 4. MOG2: Multi-Stream Isolation
STV_TEST(STVMOG2, MultiStreamIsolation) {
    const int32_t width = 32;
    const int32_t height = 32;
    const int32_t channels = 1;

    std::vector<uint8_t> stream1_frame(width * height, 30);
    std::vector<uint8_t> stream2_frame(width * height, 220);

    Mog2BackgroundSubtractor sub1;
    Mog2BackgroundSubtractor sub2;

    std::vector<uint8_t> mask1(width * height, 0);
    std::vector<uint8_t> mask2(width * height, 0);

    ImageView<const uint8_t> v1(stream1_frame.data(), width, height, channels);
    ImageView<const uint8_t> v2(stream2_frame.data(), width, height, channels);
    ImageView<uint8_t> m1(mask1.data(), width, height, channels);
    ImageView<uint8_t> m2(mask2.data(), width, height, channels);

    for (int32_t f = 0; f < 5; ++f) {
        sub1.apply(v1, m1);
        sub2.apply(v2, m2);
    }

    std::vector<uint8_t> bg1(width * height, 0);
    std::vector<uint8_t> bg2(width * height, 0);
    ImageView<uint8_t> bg1_v(bg1.data(), width, height, channels);
    ImageView<uint8_t> bg2_v(bg2.data(), width, height, channels);

    sub1.get_background_image(bg1_v);
    sub2.get_background_image(bg2_v);

    ASSERT_NEAR(static_cast<float>(bg1[16 * width + 16]), 30.0f, 2.0f);
    ASSERT_NEAR(static_cast<float>(bg2[16 * width + 16]), 220.0f, 2.0f);
}

// 5. MOG2: Resolution Reset and Memory Budget
STV_TEST(STVMOG2, ResolutionResetAndMemoryBudget) {
    Mog2Params params;
    params.max_modes = 5;
    Mog2BackgroundSubtractor mog(params);

    // Test 1080p frame size simulation
    const int32_t w_hd = 1920;
    const int32_t h_hd = 1080;
    const int32_t c_hd = 3;
    std::vector<uint8_t> dummy_hd(w_hd * h_hd * c_hd, 128);
    std::vector<uint8_t> mask_hd(w_hd * h_hd, 0);

    ImageView<const uint8_t> v_hd(dummy_hd.data(), w_hd, h_hd, c_hd);
    ImageView<uint8_t> m_hd(mask_hd.data(), w_hd, h_hd, 1);

    mog.apply(v_hd, m_hd);
    ASSERT_TRUE(mog.is_initialized());
    ASSERT_EQ(mog.width(), w_hd);
    ASSERT_EQ(mog.height(), h_hd);

    // 1920 * 1080 * 5 modes * sizeof(GaussianMode) approx 200 MB max budget
    const size_t mem = mog.memory_bytes();
    ASSERT_TRUE(mem > 50 * 1024 * 1024); // at least 50MB
    ASSERT_TRUE(mem < 300 * 1024 * 1024); // strictly under 300MB

    // Reset clears memory
    mog.reset();
    ASSERT_FALSE(mog.is_initialized());
    ASSERT_TRUE(mog.memory_bytes() < 1024);

    // Downscale to 64x64
    std::vector<uint8_t> small_frame(64 * 64, 100);
    std::vector<uint8_t> small_mask(64 * 64, 0);
    ImageView<const uint8_t> v_small(small_frame.data(), 64, 64, 1);
    ImageView<uint8_t> m_small(small_mask.data(), 64, 64, 1);
    mog.apply(v_small, m_small);

    ASSERT_TRUE(mog.is_initialized());
    ASSERT_EQ(mog.width(), 64);
    ASSERT_EQ(mog.height(), 64);
}

// 6. KNN: Static Background Convergence
STV_TEST(STVKNN, StaticBackgroundConvergence) {
    const int32_t width = 48;
    const int32_t height = 48;
    const int32_t channels = 3;
    std::vector<uint8_t> frame(width * height * channels);

    for (int32_t i = 0; i < width * height; ++i) {
        frame[i * 3 + 0] = 75;
        frame[i * 3 + 1] = 120;
        frame[i * 3 + 2] = 185;
    }

    KnnBgParams params;
    params.num_samples = 16;
    params.k_matches = 2;
    params.dist_threshold = 15.0f;
    KnnBackgroundSubtractor knn(params);

    std::vector<uint8_t> mask(width * height, 0);
    ImageView<const uint8_t> frame_view(frame.data(), width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, 1);

    for (int32_t f = 0; f < 6; ++f) {
        knn.apply(frame_view, mask_view);
    }

    int32_t fg_count = 0;
    for (int32_t i = 0; i < width * height; ++i) {
        if (mask[i] != 0) ++fg_count;
    }
    ASSERT_EQ(fg_count, 0);

    std::vector<uint8_t> bg_img(width * height * channels, 0);
    ImageView<uint8_t> bg_view(bg_img.data(), width, height, channels);
    knn.get_background_image(bg_view);

    ASSERT_EQ(bg_img[0], 75);
    ASSERT_EQ(bg_img[1], 120);
    ASSERT_EQ(bg_img[2], 185);
}

// 7. KNN: Moving Target and Consensus
STV_TEST(STVKNN, MovingTargetAndConsensus) {
    const int32_t width = 48;
    const int32_t height = 48;
    const int32_t channels = 1;
    std::vector<uint8_t> frame(width * height, 60);

    KnnBgParams params;
    params.num_samples = 16;
    params.k_matches = 2;
    params.dist_threshold = 20.0f;
    KnnBackgroundSubtractor knn(params);

    std::vector<uint8_t> mask(width * height, 0);
    ImageView<const uint8_t> frame_view(frame.data(), width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, 1);

    for (int32_t f = 0; f < 5; ++f) {
        knn.apply(frame_view, mask_view);
    }

    // Moving target of value 210 in [15..30] x [15..30]
    for (int32_t y = 15; y <= 30; ++y) {
        for (int32_t x = 15; x <= 30; ++x) {
            frame[y * width + x] = 210;
        }
    }

    knn.apply(frame_view, mask_view);

    for (int32_t y = 16; y <= 29; ++y) {
        for (int32_t x = 16; x <= 29; ++x) {
            ASSERT_EQ(mask[y * width + x], 255);
        }
    }

    ASSERT_EQ(mask[0], 0);
    ASSERT_EQ(mask[40 * width + 40], 0);
}

// 8. KNN: Early Exit and Shadow Classification
STV_TEST(STVKNN, EarlyExitAndShadowClassification) {
    const int32_t width = 40;
    const int32_t height = 40;
    const int32_t channels = 1;
    std::vector<uint8_t> frame(width * height, 200);

    KnnBgParams params;
    params.num_samples = 32;
    params.k_matches = 2;
    params.detect_shadows = true;
    params.shadow_value = 127;
    params.shadow_ratio_min = 0.5f;
    params.shadow_ratio_max = 0.85f;
    KnnBackgroundSubtractor knn(params);

    std::vector<uint8_t> mask(width * height, 0);
    ImageView<const uint8_t> frame_view(frame.data(), width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, 1);

    for (int32_t f = 0; f < 5; ++f) {
        knn.apply(frame_view, mask_view);
    }

    // Attenuated shadow region: 200 * 0.7 = 140
    for (int32_t y = 10; y <= 20; ++y) {
        for (int32_t x = 10; x <= 20; ++x) {
            frame[y * width + x] = 140;
        }
    }

    knn.apply(frame_view, mask_view);

    // Verify shadow detection
    ASSERT_EQ(mask[15 * width + 15], 127);
    ASSERT_EQ(mask[0], 0);
}
