#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <iostream>

using namespace stv::cv;

// 1. ORB: Intensity Centroid angle rotation consistency
STV_TEST(STVORB, IntensityCentroidRotation) {
    const int32_t patch_size = 31;
    const int32_t center = patch_size / 2;

    // Pattern 1: Bright mass strictly to the right of center (x > center) -> theta ~ 0 deg
    std::vector<uint8_t> patch_right(patch_size * patch_size, 10);
    for (int32_t y = 0; y < patch_size; ++y) {
        for (int32_t x = center + 1; x < patch_size; ++x) {
            patch_right[y * patch_size + x] = 220;
        }
    }

    // Pattern 2: Bright mass strictly to the bottom of center (y > center) -> theta ~ 90 deg
    std::vector<uint8_t> patch_bottom(patch_size * patch_size, 10);
    for (int32_t y = center + 1; y < patch_size; ++y) {
        for (int32_t x = 0; x < patch_size; ++x) {
            patch_bottom[y * patch_size + x] = 220;
        }
    }

    // Pattern 3: Bright mass strictly to the top of center (y < center) -> theta ~ -90 deg
    std::vector<uint8_t> patch_top(patch_size * patch_size, 10);
    for (int32_t y = 0; y < center; ++y) {
        for (int32_t x = 0; x < patch_size; ++x) {
            patch_top[y * patch_size + x] = 220;
        }
    }

    float angle_right = compute_intensity_centroid(patch_right.data(), patch_size, patch_size);
    float angle_bottom = compute_intensity_centroid(patch_bottom.data(), patch_size, patch_size);
    float angle_top = compute_intensity_centroid(patch_top.data(), patch_size, patch_size);

    ASSERT_NEAR(angle_right, 0.0f, 1.0f);
    ASSERT_NEAR(angle_bottom, 90.0f, 1.0f);
    ASSERT_NEAR(angle_top, -90.0f, 1.0f);
}

// 2. ORB: Multi-scale pyramid detection across octaves
STV_TEST(STVORB, MultiScalePyramidDetection) {
    const int32_t width = 160;
    const int32_t height = 160;

    std::vector<uint8_t> img(width * height, 25);
    // Draw small feature (10x10) and large feature (40x40)
    for (int32_t y = 25; y <= 35; ++y) {
        for (int32_t x = 25; x <= 35; ++x) img[y * width + x] = 200;
    }
    for (int32_t y = 70; y <= 110; ++y) {
        for (int32_t x = 70; x <= 110; ++x) img[y * width + x] = 220;
    }

    OrbParams params;
    params.nfeatures = 100;
    params.nlevels = 4;
    params.scale_factor = 1.25f;
    params.fast_threshold = 20;

    auto res = detect_and_compute_orb(img.data(), width, height, width, params);

    ASSERT_TRUE(res.keypoints.size() >= 4);
    ASSERT_EQ(res.descriptors.rows, static_cast<int32_t>(res.keypoints.size()));
    ASSERT_EQ(res.descriptors.cols, 32); // 256 bits = 32 bytes
    ASSERT_TRUE(res.descriptors.type == DescriptorType::BINARY_U8);
    ASSERT_TRUE(res.descriptors.metric == DescriptorMetric::HAMMING);

    // Check octave distribution: at least one keypoint in octave 0 and at least one in higher octave
    bool found_base = false;
    bool found_pyramid = false;
    for (const auto& kp : res.keypoints) {
        if (kp.octave == 0) found_base = true;
        if (kp.octave > 0) found_pyramid = true;
    }
    ASSERT_TRUE(found_base);
    ASSERT_TRUE(found_pyramid);
}

// 3. SIFT: DoG Extrema detection on synthetic Gaussian blob
STV_TEST(STVSIFT, ScaleSpaceDoGExtrema) {
    const int32_t width = 120;
    const int32_t height = 120;

    std::vector<uint8_t> img(width * height, 30);
    // Place a synthetic Gaussian blob centered at (60, 60) with sigma ~ 4.0
    const float cx = 60.0f;
    const float cy = 60.0f;
    const float blob_sig2 = 2.0f * 4.0f * 4.0f;

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const float dx = static_cast<float>(x) - cx;
            const float dy = static_cast<float>(y) - cy;
            const float val = 30.0f + 180.0f * std::exp(-(dx * dx + dy * dy) / blob_sig2);
            img[y * width + x] = static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
        }
    }

    SiftParams params;
    params.n_octaves = 3;
    params.n_octave_layers = 3;
    params.contrast_threshold = 0.03f;
    params.edge_threshold = 10.0f;

    auto res = detect_and_compute_sift(img.data(), width, height, width, params);

    ASSERT_TRUE(res.keypoints.size() > 0);
    ASSERT_EQ(res.descriptors.rows, static_cast<int32_t>(res.keypoints.size()));
    ASSERT_EQ(res.descriptors.cols, 128); // 128-D float descriptor
    ASSERT_TRUE(res.descriptors.type == DescriptorType::FLOAT_32);
    ASSERT_TRUE(res.descriptors.metric == DescriptorMetric::L2);

    // Verify at least one keypoint is located close to the blob center (60, 60)
    bool found_center_blob = false;
    for (const auto& kp : res.keypoints) {
        if (std::abs(kp.x - cx) <= 3.0f && std::abs(kp.y - cy) <= 3.0f) {
            found_center_blob = true;
            break;
        }
    }
    ASSERT_TRUE(found_center_blob);
}

// 4. SIFT: 128-D Descriptor unit normalization and clipping bounds
STV_TEST(STVSIFT, Descriptor128NormalizationAndInvariance) {
    const int32_t width = 100;
    const int32_t height = 100;

    std::vector<uint8_t> img(width * height, 30);
    // Two distinct synthetic Gaussian blobs at (35, 35) and (65, 65)
    const float blobs[2][2] = {{35.0f, 35.0f}, {65.0f, 65.0f}};
    const float blob_sig2 = 2.0f * 4.0f * 4.0f;
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            float v = 30.0f;
            for (int b = 0; b < 2; ++b) {
                float d2 = (x - blobs[b][0]) * (x - blobs[b][0]) + (y - blobs[b][1]) * (y - blobs[b][1]);
                v += 180.0f * std::exp(-d2 / blob_sig2);
            }
            img[y * width + x] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    }

    SiftParams params;
    params.n_octaves = 2;
    params.contrast_threshold = 0.02f;

    auto res = detect_and_compute_sift(img.data(), width, height, width, params);
    ASSERT_TRUE(res.descriptors.rows > 0);

    // Verify all descriptors are unit normalized and finite
    for (int32_t i = 0; i < res.descriptors.rows; ++i) {
        const float* d = res.descriptors.row_f32(i);
        float norm_sq = 0.0f;
        for (int32_t j = 0; j < 128; ++j) {
            ASSERT_FALSE(std::isnan(d[j]));
            ASSERT_FALSE(std::isinf(d[j]));
            ASSERT_TRUE(d[j] >= 0.0f);
            ASSERT_TRUE(d[j] <= 1.0f); // Unit L2 normalized vector component bound
            norm_sq += d[j] * d[j];
        }
        const float l2_norm = std::sqrt(norm_sq);
        ASSERT_NEAR(l2_norm, 1.0f, 0.05f);
    }
}

// 5. SURF: Integral box Hessian and 64-D Haar wavelet descriptor
STV_TEST(STVSURF, HaarDescriptor64Dimension) {
    const int32_t width = 120;
    const int32_t height = 120;

    std::vector<uint8_t> img(width * height, 30);
    // Synthetic checkerboard block
    for (int32_t y = 40; y <= 80; ++y) {
        for (int32_t x = 40; x <= 80; ++x) {
            if (((x / 6) + (y / 6)) % 2 == 0) img[y * width + x] = 220;
        }
    }

    SurfParams params;
    params.hessian_threshold = 80.0f;
    params.n_octaves = 3;
    params.upright = false;

    auto res = detect_and_compute_surf(img.data(), width, height, width, params);

    ASSERT_TRUE(res.keypoints.size() > 0);
    ASSERT_EQ(res.descriptors.rows, static_cast<int32_t>(res.keypoints.size()));
    ASSERT_EQ(res.descriptors.cols, 64); // 64-D float descriptor
    ASSERT_TRUE(res.descriptors.type == DescriptorType::FLOAT_32);
    ASSERT_TRUE(res.descriptors.metric == DescriptorMetric::L2);

    // Verify L2 unit normalization for 64-D vectors
    for (int32_t i = 0; i < res.descriptors.rows; ++i) {
        const float* d = res.descriptors.row_f32(i);
        float norm_sq = 0.0f;
        for (int32_t j = 0; j < 64; ++j) {
            ASSERT_FALSE(std::isnan(d[j]));
            ASSERT_FALSE(std::isinf(d[j]));
            norm_sq += d[j] * d[j];
        }
        const float l2_norm = std::sqrt(norm_sq);
        ASSERT_NEAR(l2_norm, 1.0f, 0.05f);
    }
}

// 6. FLANN: Randomized KD-Tree construction and deterministic 1-NN query
STV_TEST(STVFLANN, RandomizedKDTreeConstructionAndSearch) {
    const int32_t num_items = 150;
    const int32_t dims = 64;

    DescriptorMatrix dataset;
    dataset.allocate_float(num_items, dims, DescriptorMetric::L2);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int32_t i = 0; i < num_items; ++i) {
        float* row = dataset.row_f32(i);
        float norm_sq = 0.0f;
        for (int32_t d = 0; d < dims; ++d) {
            row[d] = dist(rng);
            norm_sq += row[d] * row[d];
        }
        const float inv_norm = 1.0f / std::sqrt(norm_sq);
        for (int32_t d = 0; d < dims; ++d) row[d] *= inv_norm;
    }

    IndexParams params;
    params.num_trees = 4;
    params.checks = 32;
    params.seed = 42;

    ApproxNearestNeighborIndex index;
    index.build(dataset, params);
    ASSERT_EQ(index.size(), num_items);
    ASSERT_FALSE(index.empty());

    // Query 5 exact elements from dataset -> distance must be exactly 0.0 and index must match
    DescriptorMatrix queries;
    queries.allocate_float(5, dims, DescriptorMetric::L2);
    int32_t target_indices[5] = {0, 15, 42, 88, 140};

    for (int32_t q = 0; q < 5; ++q) {
        std::copy_n(dataset.row_f32(target_indices[q]), dims, queries.row_f32(q));
    }

    auto knn = index.knn_search(queries, 1);
    ASSERT_EQ(knn.size(), 5);

    for (int32_t q = 0; q < 5; ++q) {
        ASSERT_TRUE(knn[q].size() >= 1);
        ASSERT_EQ(knn[q][0].train_idx, target_indices[q]);
        ASSERT_NEAR(knn[q][0].distance, 0.0f, 0.001f);
    }
}

// 7. FLANN: High Recall@1 against exact Brute-Force Matcher
STV_TEST(STVFLANN, RecallAgainstExactBF) {
    const int32_t num_items = 200;
    const int32_t dims = 64;
    const int32_t num_queries = 25;

    DescriptorMatrix dataset;
    dataset.allocate_float(num_items, dims, DescriptorMetric::L2);

    DescriptorMatrix queries;
    queries.allocate_float(num_queries, dims, DescriptorMetric::L2);

    std::mt19937 rng(9999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int32_t i = 0; i < num_items; ++i) {
        float* row = dataset.row_f32(i);
        for (int32_t d = 0; d < dims; ++d) row[d] = dist(rng);
    }
    for (int32_t q = 0; q < num_queries; ++q) {
        float* row = queries.row_f32(q);
        for (int32_t d = 0; d < dims; ++d) row[d] = dist(rng);
    }

    IndexParams params;
    params.num_trees = 4;
    params.checks = 48; // Budget sufficient for high recall
    params.seed = 42;

    ApproxNearestNeighborIndex index;
    index.build(dataset, params);

    const float recall = index.compute_recall_against_exact(queries, 1);
    // Expect at least 80% recall on 200 items with 48 checks
    ASSERT_TRUE(recall >= 0.80f);
}
