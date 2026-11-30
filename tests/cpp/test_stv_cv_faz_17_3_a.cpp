#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <numeric>
#include <iostream>

using namespace stv::cv;

// 1. FAST: Flat field produces 0 corners; synthetic rectangular box corners detected
STV_TEST(STVFAST, SyntheticCornersAndFlatField) {
    const int32_t width = 100;
    const int32_t height = 100;

    // Test A: Uniform flat image (intensity 128) -> must yield 0 corners
    std::vector<uint8_t> flat(width * height, 128);
    FastParams params;
    params.threshold = 20;
    params.arc_length = 9;
    params.nonmax_suppression = true;

    auto flat_kps = detect_fast(flat.data(), width, height, width, params);
    ASSERT_EQ(flat_kps.size(), 0);

    // Test B: High-contrast synthetic white box [30..70] x [30..70] on dark background (val 20)
    std::vector<uint8_t> box_img(width * height, 20);
    for (int32_t y = 30; y <= 70; ++y) {
        for (int32_t x = 30; x <= 70; ++x) {
            box_img[y * width + x] = 220;
        }
    }

    auto box_kps = detect_fast(box_img.data(), width, height, width, params);
    ASSERT_TRUE(box_kps.size() >= 4);

    // Verify corners detected around the 4 box vertices: (30, 30), (70, 30), (30, 70), (70, 70)
    bool found_top_left = false;
    bool found_top_right = false;
    bool found_bottom_left = false;
    bool found_bottom_right = false;

    for (const auto& kp : box_kps) {
        if (std::abs(kp.x - 30.0f) <= 2.0f && std::abs(kp.y - 30.0f) <= 2.0f) found_top_left = true;
        if (std::abs(kp.x - 70.0f) <= 2.0f && std::abs(kp.y - 30.0f) <= 2.0f) found_top_right = true;
        if (std::abs(kp.x - 30.0f) <= 2.0f && std::abs(kp.y - 70.0f) <= 2.0f) found_bottom_left = true;
        if (std::abs(kp.x - 70.0f) <= 2.0f && std::abs(kp.y - 70.0f) <= 2.0f) found_bottom_right = true;
    }

    ASSERT_TRUE(found_top_left);
    ASSERT_TRUE(found_top_right);
    ASSERT_TRUE(found_bottom_left);
    ASSERT_TRUE(found_bottom_right);
}

// 2. FAST: Illumination offset shift preserves keypoint coordinates exactly
STV_TEST(STVFAST, IlluminationInvarianceAndThreshold) {
    const int32_t width = 80;
    const int32_t height = 80;

    std::vector<uint8_t> base_img(width * height, 30);
    // Draw bright block in center
    for (int32_t y = 30; y <= 50; ++y) {
        for (int32_t x = 30; x <= 50; ++x) {
            base_img[y * width + x] = 200;
        }
    }

    // Add +30 uniform offset without saturating
    std::vector<uint8_t> shifted_img(width * height);
    for (size_t i = 0; i < base_img.size(); ++i) {
        shifted_img[i] = static_cast<uint8_t>(base_img[i] + 30);
    }

    FastParams params;
    params.threshold = 30;
    params.nonmax_suppression = true;

    auto base_kps = detect_fast(base_img.data(), width, height, width, params);
    auto shifted_kps = detect_fast(shifted_img.data(), width, height, width, params);

    ASSERT_EQ(base_kps.size(), shifted_kps.size());
    ASSERT_TRUE(base_kps.size() >= 4);

    for (size_t i = 0; i < base_kps.size(); ++i) {
        ASSERT_NEAR(base_kps[i].x, shifted_kps[i].x, 0.001f);
        ASSERT_NEAR(base_kps[i].y, shifted_kps[i].y, 0.001f);
        ASSERT_NEAR(base_kps[i].response, shifted_kps[i].response, 0.001f);
    }
}

// 3. FAST: Non-maximum suppression suppresses weak neighbors; max_keypoints sorts deterministically
STV_TEST(STVFAST, NonMaxSuppressionAndTopK) {
    const int32_t width = 80;
    const int32_t height = 80;

    std::vector<uint8_t> img(width * height, 40);
    // Draw 3 bright rectangles with different contrasts
    for (int32_t y = 15; y <= 25; ++y) {
        for (int32_t x = 15; x <= 25; ++x) img[y * width + x] = 160;
    }
    for (int32_t y = 15; y <= 25; ++y) {
        for (int32_t x = 50; x <= 60; ++x) img[y * width + x] = 210;
    }
    for (int32_t y = 50; y <= 60; ++y) {
        for (int32_t x = 30; x <= 40; ++x) img[y * width + x] = 250;
    }

    FastParams params_no_nms;
    params_no_nms.threshold = 20;
    params_no_nms.nonmax_suppression = false;
    auto kps_no_nms = detect_fast(img.data(), width, height, width, params_no_nms);

    FastParams params_nms;
    params_nms.threshold = 20;
    params_nms.nonmax_suppression = true;
    auto kps_nms = detect_fast(img.data(), width, height, width, params_nms);

    // NMS must prune redundant adjacent responses
    ASSERT_TRUE(kps_no_nms.size() > kps_nms.size());

    // Test max_keypoints = 3 (returns top 3 strongest)
    FastParams params_top3 = params_nms;
    params_top3.max_keypoints = 3;
    auto kps_top3 = detect_fast(img.data(), width, height, width, params_top3);

    ASSERT_EQ(kps_top3.size(), 3);
    // Check descending order of response
    ASSERT_TRUE(kps_top3[0].response >= kps_top3[1].response);
    ASSERT_TRUE(kps_top3[1].response >= kps_top3[2].response);
}

// 4. BRIEF: Deterministic bit packing and bitwise popcount
STV_TEST(STVBRIEF, DeterministicBitPackingAndPopcount) {
    const int32_t width = 64;
    const int32_t height = 64;

    std::vector<uint8_t> img(width * height);
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            img[y * width + x] = static_cast<uint8_t>((x * 3 + y * 7 + 13) % 256);
        }
    }

    std::vector<KeyPoint> kps = {
        KeyPoint(32.0f, 32.0f, 7.0f),
        KeyPoint(25.0f, 40.0f, 7.0f)
    };

    BriefParams params;
    params.descriptor_bytes = 32; // 256 bits

    DescriptorMatrix desc1, desc2;
    auto valid_kps1 = compute_brief(img.data(), width, height, width, kps, desc1, params);
    auto valid_kps2 = compute_brief(img.data(), width, height, width, kps, desc2, params);

    ASSERT_EQ(valid_kps1.size(), 2);
    ASSERT_EQ(desc1.rows, 2);
    ASSERT_EQ(desc1.cols, 32);

    // Byte-for-byte exact equality between repeated runs
    for (size_t i = 0; i < desc1.data_u8.size(); ++i) {
        ASSERT_EQ(desc1.data_u8[i], desc2.data_u8[i]);
    }
}

// 5. BRIEF: Hamming distance between identical vs inverted patches
STV_TEST(STVBRIEF, HammingDistanceMetrics) {
    const int32_t width = 64;
    const int32_t height = 64;

    std::vector<uint8_t> img_orig(width * height);
    std::vector<uint8_t> img_inv(width * height);

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t val = static_cast<uint8_t>((x * x + y * y) % 256);
            img_orig[y * width + x] = val;
            img_inv[y * width + x] = static_cast<uint8_t>(255 - val);
        }
    }

    std::vector<KeyPoint> kps = { KeyPoint(32.0f, 32.0f, 7.0f) };

    DescriptorMatrix desc_orig, desc_inv;
    compute_brief(img_orig.data(), width, height, width, kps, desc_orig);
    compute_brief(img_inv.data(), width, height, width, kps, desc_inv);

    // Test self-distance: d_H(A, A) must be 0
    MatcherParams mparams;
    mparams.metric = DescriptorMetric::HAMMING;
    mparams.ratio_threshold = 0.0f; // disabled

    auto self_matches = match_descriptors(desc_orig, desc_orig, mparams);
    ASSERT_EQ(self_matches.size(), 1);
    ASSERT_NEAR(self_matches[0].distance, 0.0f, 0.001f);

    // Test inverted patch: bit comparison (val1 < val2) will be flipped for most pairs
    auto inv_matches = match_descriptors(desc_orig, desc_inv, mparams);
    ASSERT_EQ(inv_matches.size(), 1);
    ASSERT_TRUE(inv_matches[0].distance >= 200.0f); // High Hamming distance close to 256
}

// 6. BFMatcher: Exact KNN search, deterministic tie-break, and Lowe's ratio test
STV_TEST(STVBFMatcher, ExactKNNAndLoweRatio) {
    DescriptorMatrix query, train;
    query.allocate_binary(1, 32, DescriptorMetric::HAMMING);
    train.allocate_binary(3, 32, DescriptorMetric::HAMMING);

    // Query: all zeros
    std::fill(query.data_u8.begin(), query.data_u8.end(), 0);

    // Train 0: 2 bits set (distance 2)
    std::fill(train.data_u8.begin(), train.data_u8.end(), 0);
    train.row_u8(0)[0] = 0x03; // 2 bits set -> dist 2

    // Train 1: 10 bits set (distance 10)
    train.row_u8(1)[0] = 0xFF; // 8 bits
    train.row_u8(1)[1] = 0x03; // +2 bits -> dist 10

    // Train 2: 20 bits set (distance 20)
    train.row_u8(2)[0] = 0xFF;
    train.row_u8(2)[1] = 0xFF;
    train.row_u8(2)[2] = 0x0F;

    // KNN with k = 2
    auto knn = match_knn(query, train, 2, DescriptorMetric::HAMMING);
    ASSERT_EQ(knn.size(), 1);
    ASSERT_EQ(knn[0].size(), 2);
    ASSERT_EQ(knn[0][0].train_idx, 0);
    ASSERT_NEAR(knn[0][0].distance, 2.0f, 0.001f);
    ASSERT_EQ(knn[0][1].train_idx, 1);
    ASSERT_NEAR(knn[0][1].distance, 10.0f, 0.001f);

    // Match with Lowe's ratio test: ratio = 2 / 10 = 0.2 < 0.8 -> match should pass
    MatcherParams params;
    params.metric = DescriptorMetric::HAMMING;
    params.ratio_threshold = 0.8f;
    auto matches = match_descriptors(query, train, params);
    ASSERT_EQ(matches.size(), 1);
    ASSERT_EQ(matches[0].train_idx, 0);

    // Now change Train 1 to distance 2.2 -> ratio = 2 / 2.2 = 0.909 > 0.8 -> match should be rejected
    train.row_u8(1)[0] = 0x03;
    train.row_u8(1)[1] = 0x00; // Train 1 now has distance 2 as well!
    // With d1 = 2, d2 = 2, ratio = 1.0 >= 0.8 -> rejected
    auto matches_ambiguous = match_descriptors(query, train, params);
    ASSERT_EQ(matches_ambiguous.size(), 0);
}

// 7. BFMatcher: Mutual Cross-Check filtering
STV_TEST(STVBFMatcher, MutualCrossCheck) {
    DescriptorMatrix query, train;
    query.allocate_binary(2, 32, DescriptorMetric::HAMMING);
    train.allocate_binary(2, 32, DescriptorMetric::HAMMING);

    // Query 0: distance 5 to Train 0, distance 1 to Train 1 -> Best for Q0 is T1
    query.row_u8(0)[0] = 0x00;
    // Query 1: distance 10 to Train 0, distance 0 to Train 1 -> Best for Q1 is T1
    query.row_u8(1)[0] = 0x0F;

    train.row_u8(0)[0] = 0x1F;
    train.row_u8(1)[0] = 0x0F; // Matches Q1 with distance 0!

    MatcherParams params;
    params.metric = DescriptorMetric::HAMMING;
    params.ratio_threshold = 0.0f; // disabled
    params.cross_check = true;     // active

    auto matches = match_descriptors(query, train, params);

    // For T1, best query is Q1 (dist 0 vs dist 4).
    // So Q0 -> T1 is NOT mutual! Only Q1 -> T1 is mutual.
    ASSERT_EQ(matches.size(), 1);
    ASSERT_EQ(matches[0].query_idx, 1);
    ASSERT_EQ(matches[0].train_idx, 1);
}

// 8. End-to-End Pipeline: FAST + BRIEF + BFMatcher on translated synthetic image
STV_TEST(STVPipeline, EndToEndFeatureMatching) {
    const int32_t width = 120;
    const int32_t height = 120;
    const int32_t shift_x = 4;
    const int32_t shift_y = 4;

    std::vector<uint8_t> img1(width * height, 25);
    std::vector<uint8_t> img2(width * height, 25);

    // Place 4 distinct geometric features in img1
    auto draw_feature = [](std::vector<uint8_t>& canvas, int32_t w, int32_t ox, int32_t oy) {
        for (int32_t y = 0; y < 14; ++y) {
            for (int32_t x = 0; x < 14; ++x) {
                if ((x + y) % 3 == 0) {
                    canvas[(oy + y) * w + (ox + x)] = 210;
                }
            }
        }
    };

    draw_feature(img1, width, 25, 25);
    draw_feature(img1, width, 75, 25);
    draw_feature(img1, width, 25, 75);
    draw_feature(img1, width, 75, 75);

    // Place identical features in img2 shifted by (+4, +4)
    draw_feature(img2, width, 25 + shift_x, 25 + shift_y);
    draw_feature(img2, width, 75 + shift_x, 25 + shift_y);
    draw_feature(img2, width, 25 + shift_x, 75 + shift_y);
    draw_feature(img2, width, 75 + shift_x, 75 + shift_y);

    FastParams fparams;
    fparams.threshold = 30;
    fparams.nonmax_suppression = true;

    auto kps1_raw = detect_fast(img1.data(), width, height, width, fparams);
    auto kps2_raw = detect_fast(img2.data(), width, height, width, fparams);

    ASSERT_TRUE(kps1_raw.size() >= 4);
    ASSERT_TRUE(kps2_raw.size() >= 4);

    DescriptorMatrix desc1, desc2;
    BriefParams bparams;
    bparams.descriptor_bytes = 32;

    auto kps1 = compute_brief(img1.data(), width, height, width, kps1_raw, desc1, bparams);
    auto kps2 = compute_brief(img2.data(), width, height, width, kps2_raw, desc2, bparams);

    ASSERT_TRUE(kps1.size() >= 4);
    ASSERT_TRUE(kps2.size() >= 4);

    MatcherParams mparams;
    mparams.metric = DescriptorMetric::HAMMING;
    mparams.ratio_threshold = 0.85f;
    mparams.cross_check = true;

    auto matches = match_descriptors(desc1, desc2, mparams);
    ASSERT_TRUE(matches.size() >= 4);

    // Verify inlier rate: matched keypoints should have delta_x ~ 4 and delta_y ~ 4
    int32_t inlier_count = 0;
    for (const auto& m : matches) {
        const auto& q = kps1[m.query_idx];
        const auto& t = kps2[m.train_idx];

        const float dx = t.x - q.x;
        const float dy = t.y - q.y;

        if (std::abs(dx - static_cast<float>(shift_x)) <= 1.0f &&
            std::abs(dy - static_cast<float>(shift_y)) <= 1.0f) {
            ++inlier_count;
        }
    }

    const float inlier_ratio = static_cast<float>(inlier_count) / static_cast<float>(matches.size());
    ASSERT_TRUE(inlier_ratio >= 0.80f);
}
