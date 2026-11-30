// tests/cpp/test_training_kernels.cpp
#include "test_framework.hpp"
#include "stv/training/hungarian_matcher.hpp"
#include "stv/training/losses.hpp"
#include "stv/training/weight_surgery.hpp"
#include "stv/training/lora_injector.hpp"
#include "stv/training/ema_tracker.hpp"
#include "stv/training/trainer_loop.hpp"

#include <vector>
#include <cmath>
#include <iostream>
#include <numeric>

using namespace stv::training;

STV_TEST(TrainingKernels, JonkerVolgenantLAPJV) {
    // 4 queries (rows), 2 ground-truth targets (cols)
    // Cost matrix:
    // Q0: [0.1, 0.9]  -> Q0 best for GT0
    // Q1: [0.8, 0.2]  -> Q1 best for GT1
    // Q2: [0.5, 0.5]
    // Q3: [0.9, 0.9]
    std::vector<float> cost = {
        0.1f, 0.9f,
        0.8f, 0.2f,
        0.5f, 0.5f,
        0.9f, 0.9f
    };
    int64_t Q = 4;
    int64_t M = 2;

    MatchResult res = solve_rectangular_jonker_volgenant(cost.data(), Q, M);
    ASSERT_EQ(res.query_indices.size(), static_cast<size_t>(2));
    ASSERT_EQ(res.gt_indices.size(), static_cast<size_t>(2));

    // GT0 should be matched to Q0 (0)
    // GT1 should be matched to Q1 (1)
    ASSERT_EQ(res.query_indices[0], 0);
    ASSERT_EQ(res.gt_indices[0], 0);
    ASSERT_EQ(res.query_indices[1], 1);
    ASSERT_EQ(res.gt_indices[1], 1);
}

STV_TEST(TrainingKernels, VarifocalLossAndGradient) {
    // 1. Positive case: target_q = 0.8
    float logit_pos = 1.386f; // sigmoid(1.386) ~= 0.8
    float vfl_pos = compute_vfl_scalar(logit_pos, 0.8f);
    ASSERT_TRUE(std::isfinite(vfl_pos));
    ASSERT_TRUE(vfl_pos >= 0.0f);

    float grad_pos = compute_vfl_grad_scalar(logit_pos, 0.8f);
    // Since p ~= 0.8 and q = 0.8, grad ~= 0.8 * (0.8 - 0.8) = 0.0
    ASSERT_NEAR(grad_pos, 0.0f, 0.01f);

    // 2. Negative case: target_q = 0.0
    float logit_neg = -2.0f; // sigmoid(-2) ~= 0.1192
    float vfl_neg = compute_vfl_scalar(logit_neg, 0.0f);
    ASSERT_TRUE(std::isfinite(vfl_neg));
    ASSERT_TRUE(vfl_neg >= 0.0f);

    // Finite difference check for negative gradient
    float eps = 1e-4f;
    float l_plus = compute_vfl_scalar(logit_neg + eps, 0.0f);
    float l_minus = compute_vfl_scalar(logit_neg - eps, 0.0f);
    float num_grad = (l_plus - l_minus) / (2.0f * eps);
    float ana_grad = compute_vfl_grad_scalar(logit_neg, 0.0f);
    ASSERT_NEAR(ana_grad, num_grad, 1e-3f);
}

STV_TEST(TrainingKernels, ScyllaIoUAlgebraic) {
    // Test exact match: SIoU should be 0.0 (IoU = 1.0, dist = 0, shape = 0)
    float iou = 0.0f;
    float siou_identical = compute_siou_f32(100.0f, 100.0f, 50.0f, 50.0f,
                                            100.0f, 100.0f, 50.0f, 50.0f,
                                            iou);
    ASSERT_NEAR(iou, 1.0f, 1e-5f);
    ASSERT_NEAR(siou_identical, 0.0f, 1e-4f);

    // Test displaced box
    float siou_displaced = compute_siou_f32(100.0f, 100.0f, 50.0f, 50.0f,
                                            120.0f, 120.0f, 60.0f, 60.0f,
                                            iou);
    ASSERT_TRUE(iou < 1.0f);
    ASSERT_TRUE(siou_displaced > 0.0f);
    ASSERT_TRUE(std::isfinite(siou_displaced));
}

STV_TEST(TrainingKernels, LaplaceBeltrami2D) {
    const int64_t H = 5;
    const int64_t W = 5;
    std::vector<float> mask(H * W, 0.0f);
    // Put a solid 3x3 square inside
    for (int64_t y = 1; y <= 3; ++y) {
        for (int64_t x = 1; x <= 3; ++x) {
            mask[y * W + x] = 1.0f;
        }
    }

    std::vector<float> edges(H * W, 0.0f);
    compute_laplace_beltrami_2d_f32(mask.data(), edges.data(), H, W);

    // Center pixel (2, 2) is entirely surrounded by 1.0 -> laplacian should be 8*1 - 8*1 = 0
    ASSERT_NEAR(edges[2 * W + 2], 0.0f, 1e-5f);

    // Corner pixel of the square (1, 1) has 3 neighbors that are 1 and 5 neighbors that are 0
    // Lap = 8*1 - (3*1) = 5.0
    ASSERT_TRUE(edges[1 * W + 1] > 0.0f);
}

STV_TEST(TrainingKernels, LoRAWeightFolding) {
    const int64_t out_dim = 4;
    const int64_t in_dim = 4;
    const int64_t rank = 2;
    const float scale = 2.0f; // alpha / r

    std::vector<float> w_base(out_dim * in_dim, 1.0f);
    std::vector<float> w_orig = w_base;

    std::vector<float> lora_a = {
        0.5f, 0.2f, 0.1f, -0.4f,
        0.1f, -0.3f, 0.6f, 0.2f
    };
    std::vector<float> lora_b = {
        0.3f, -0.1f,
        0.2f, 0.5f,
        -0.4f, 0.2f,
        0.1f, 0.1f
    };

    // Merge LoRA into base weights
    merge_lora_into_weight_cpu(w_base.data(), lora_a.data(), lora_b.data(), out_dim, in_dim, rank, scale);

    // Verify weights changed
    bool modified = false;
    for (size_t i = 0; i < w_base.size(); ++i) {
        if (std::abs(w_base[i] - w_orig[i]) > 1e-4f) {
            modified = true;
            break;
        }
    }
    ASSERT_TRUE(modified);

    // Unmerge and verify zero difference from original
    unmerge_lora_from_weight_cpu(w_base.data(), lora_a.data(), lora_b.data(), out_dim, in_dim, rank, scale);
    for (size_t i = 0; i < w_base.size(); ++i) {
        ASSERT_NEAR(w_base[i], w_orig[i], 1e-5f);
    }
}

STV_TEST(TrainingKernels, EMAShadowTracking) {
    const int64_t count = 4;
    std::vector<float> shadow = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> curr   = {2.0f, 3.0f, 4.0f, 5.0f};

    double decay_0 = compute_ema_warmup_decay(0.9998, 0); // step 0 -> (1)/(10) = 0.1
    ASSERT_NEAR(decay_0, 0.1, 1e-4);

    double decay_100k = compute_ema_warmup_decay(0.9998, 100000); // step 100k -> 0.9998
    ASSERT_NEAR(decay_100k, 0.9998, 1e-5);

    // Update with beta = 0.5
    update_ema_buffer_cpu(shadow.data(), curr.data(), count, 0.5);
    // shadow[0] = 0.5 * 1.0 + 0.5 * 2.0 = 1.5
    ASSERT_NEAR(shadow[0], 1.5f, 1e-5f);
    // shadow[3] = 0.5 * 4.0 + 0.5 * 5.0 = 4.5
    ASSERT_NEAR(shadow[3], 4.5f, 1e-5f);
}

STV_TEST(TrainingKernels, BayesianPriorBiasAndSVDMorph) {
    float bias_001 = compute_prior_bias_f32(0.01f);
    // -ln(99) ~= -4.59511985
    ASSERT_NEAR(bias_001, -4.59512f, 1e-4f);

    // Test SVD spectral weight morphing RMS preservation
    const int64_t c_old = 4;
    const int64_t d_dim = 8;
    const int64_t c_new = 2; // Class reduction

    std::vector<float> w_old(c_old * d_dim);
    for (int64_t i = 0; i < c_old * d_dim; ++i) {
        w_old[i] = static_cast<float>(i + 1) * 0.1f;
    }

    std::vector<float> w_new(c_new * d_dim, 0.0f);
    svd_morph_linear_weight_cpu(w_old.data(), c_old, d_dim, c_new, w_new.data());

    // Calculate row RMS of both
    double old_norm = 0.0;
    for (float v : w_old) old_norm += v * v;
    double old_rms = std::sqrt(old_norm / c_old);

    double new_norm = 0.0;
    for (float v : w_new) new_norm += v * v;
    double new_rms = std::sqrt(new_norm / c_new);

    ASSERT_NEAR(old_rms, new_rms, 1e-3);
}

STV_TEST(TrainingKernels, CosineWarmupLRScheduler) {
    int64_t warmup = 10;
    int64_t total = 100;
    double base_lr = 1e-3;
    double min_lr = 1e-5;

    // t = 0: min_lr
    double lr_0 = compute_cosine_warmup_lr(0, warmup, total, base_lr, min_lr);
    ASSERT_NEAR(lr_0, min_lr, 1e-7);

    // t = 10: base_lr
    double lr_10 = compute_cosine_warmup_lr(10, warmup, total, base_lr, min_lr);
    ASSERT_NEAR(lr_10, base_lr, 1e-7);

    // t = 100: min_lr
    double lr_100 = compute_cosine_warmup_lr(100, warmup, total, base_lr, min_lr);
    ASSERT_NEAR(lr_100, min_lr, 1e-7);
}
