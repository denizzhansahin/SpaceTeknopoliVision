#include "test_framework.hpp"
#include "stv/nn/distillation_ops.hpp"

#include <vector>
#include <cmath>

using namespace stv::nn;

STV_TEST(DistillationOpsTest, KLDivergenceIdenticalDistributions) {
    float logits[4] = {2.0f, 1.0f, 0.5f, -1.0f};

    // When student and teacher logits are identical, KL divergence must be 0
    float loss = kl_divergence_distillation_loss(logits, logits, 4, 2.0f);
    ASSERT_NEAR(loss, 0.0f, 1e-5f);
}

STV_TEST(DistillationOpsTest, KLDivergenceDifferentDistributions) {
    float student_logits[3] = {1.0f, 0.0f, 0.0f};
    float teacher_logits[3] = {0.0f, 2.0f, 0.0f};

    float loss_t1 = kl_divergence_distillation_loss(student_logits, teacher_logits, 3, 1.0f);
    float loss_t2 = kl_divergence_distillation_loss(student_logits, teacher_logits, 3, 2.0f);

    // KL divergence must be strictly positive
    ASSERT_TRUE(loss_t1 > 0.0f);
    ASSERT_TRUE(loss_t2 > 0.0f);
}

STV_TEST(DistillationOpsTest, FeatureMSELoss) {
    float s[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float t[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float t_diff[4] = {2.0f, 2.0f, 3.0f, 4.0f}; // diff is [1, 0, 0, 0], diff^2 = 1, mse = 0.25

    ASSERT_NEAR(feature_mse_loss(s, t, 4), 0.0f, 1e-6f);
    ASSERT_NEAR(feature_mse_loss(s, t_diff, 4), 0.25f, 1e-6f);
}

STV_TEST(DistillationOpsTest, FeatureCosineAlignment) {
    float s[2] = {1.0f, 0.0f};
    float t_same[2] = {5.0f, 0.0f};
    float t_opp[2] = {-3.0f, 0.0f};

    // Parallel -> cosine = 1, loss = 1 - 1 = 0
    ASSERT_NEAR(feature_cosine_alignment_loss(s, t_same, 2), 0.0f, 1e-5f);

    // Opposite -> cosine = -1, loss = 1 - (-1) = 2
    ASSERT_NEAR(feature_cosine_alignment_loss(s, t_opp, 2), 2.0f, 1e-5f);
}

STV_TEST(DistillationOpsTest, CenteringEMAUpdate) {
    float center[3] = {0.0f, 0.0f, 0.0f};
    float batch_mean[3] = {1.0f, 2.0f, 3.0f};

    // Momentum 0.9: new = 0.9 * 0 + 0.1 * mean = [0.1, 0.2, 0.3]
    centering_ema_update(batch_mean, center, 3, 0.9f);

    ASSERT_NEAR(center[0], 0.1f, 1e-5f);
    ASSERT_NEAR(center[1], 0.2f, 1e-5f);
    ASSERT_NEAR(center[2], 0.3f, 1e-5f);
}
