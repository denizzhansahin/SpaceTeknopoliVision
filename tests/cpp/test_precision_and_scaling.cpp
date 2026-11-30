#include "test_framework.hpp"
#include "stv/nn/precision_policy.hpp"
#include "stv/nn/tensor_statistics.hpp"

#include <vector>
#include <cmath>
#include <limits>

using namespace stv::nn;

STV_TEST(PrecisionAndScalingTest, PrecisionModeNaming) {
    ASSERT_EQ(precision_mode_name(PrecisionMode::FP32), std::string("FP32"));
    ASSERT_EQ(precision_mode_name(PrecisionMode::FP16), std::string("FP16"));
    ASSERT_EQ(precision_mode_name(PrecisionMode::BF16), std::string("BF16"));
    ASSERT_EQ(precision_mode_name(PrecisionMode::INT8), std::string("INT8"));
}

STV_TEST(PrecisionAndScalingTest, GradScalerSuccessfulGrowth) {
    GradScalerState scaler{};
    scaler.scale = 1024.0f;
    scaler.growth_interval = 3;
    scaler.growth_factor = 2.0f;

    // Step 1: finite
    bool s1 = scaler.update(false);
    ASSERT_TRUE(s1);
    ASSERT_EQ(scaler.successful_steps, 1u);
    ASSERT_NEAR(scaler.scale, 1024.0f, 1e-4f);

    // Step 2: finite
    bool s2 = scaler.update(false);
    ASSERT_TRUE(s2);
    ASSERT_EQ(scaler.successful_steps, 2u);
    ASSERT_NEAR(scaler.scale, 1024.0f, 1e-4f);

    // Step 3: finite -> triggers growth!
    bool s3 = scaler.update(false);
    ASSERT_TRUE(s3);
    ASSERT_EQ(scaler.successful_steps, 0u);
    ASSERT_NEAR(scaler.scale, 2048.0f, 1e-4f);
}

STV_TEST(PrecisionAndScalingTest, GradScalerInfNanBackoff) {
    GradScalerState scaler{};
    scaler.scale = 2048.0f;
    scaler.backoff_factor = 0.5f;

    // Simulate inf/nan encountered
    bool s = scaler.update(true);
    ASSERT_TRUE(!s);
    ASSERT_NEAR(scaler.scale, 1024.0f, 1e-4f);
    ASSERT_EQ(scaler.successful_steps, 0u);
    ASSERT_EQ(scaler.skipped_steps, 1u);

    // Second inf/nan encountered
    s = scaler.update(true);
    ASSERT_TRUE(!s);
    ASSERT_NEAR(scaler.scale, 512.0f, 1e-4f);
    ASSERT_EQ(scaler.skipped_steps, 2u);
}

STV_TEST(PrecisionAndScalingTest, FiniteGradientChecker) {
    float valid_grads[4] = {0.1f, -0.5f, 1.2f, 0.0f};
    size_t err_idx = 999;
    ASSERT_TRUE(FiniteGradientChecker::is_finite(valid_grads, 4, &err_idx));

    float nan_grads[4] = {0.1f, std::numeric_limits<float>::quiet_NaN(), 1.2f, 0.0f};
    ASSERT_TRUE(!FiniteGradientChecker::is_finite(nan_grads, 4, &err_idx));
    ASSERT_EQ(err_idx, 1u);

    float inf_grads[4] = {0.1f, -0.5f, std::numeric_limits<float>::infinity(), 0.0f};
    ASSERT_TRUE(!FiniteGradientChecker::is_finite(inf_grads, 4, &err_idx));
    ASSERT_EQ(err_idx, 2u);
}

STV_TEST(PrecisionAndScalingTest, TensorStatisticsComputation) {
    // Array: [0, 2, 4, 6] -> n=4, min=0, max=6, mean=3, var=((0-3)^2+(2-3)^2+(4-3)^2+(6-3)^2)/4 = (9+1+1+9)/4 = 5.0
    // sparsity: 1 zero out of 4 = 0.25
    float data[4] = {0.0f, 2.0f, 4.0f, 6.0f};
    auto stats = compute_tensor_statistics(data, 4);

    ASSERT_EQ(stats.num_elements, 4u);
    ASSERT_NEAR(stats.min_val, 0.0f, 1e-5f);
    ASSERT_NEAR(stats.max_val, 6.0f, 1e-5f);
    ASSERT_NEAR(stats.mean, 3.0f, 1e-5f);
    ASSERT_NEAR(stats.variance, 5.0f, 1e-5f);
    ASSERT_NEAR(stats.std_dev, std::sqrt(5.0f), 1e-5f);
    ASSERT_NEAR(stats.sparsity, 0.25f, 1e-5f);
    ASSERT_EQ(stats.nan_count, 0u);
    ASSERT_EQ(stats.inf_count, 0u);
    ASSERT_TRUE(stats.is_finite());
}

STV_TEST(PrecisionAndScalingTest, TensorStatisticsWithNaNAndInf) {
    float data[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, std::numeric_limits<float>::infinity()};
    auto stats = compute_tensor_statistics(data, 4);

    ASSERT_EQ(stats.num_elements, 4u);
    ASSERT_EQ(stats.nan_count, 1u);
    ASSERT_EQ(stats.inf_count, 1u);
    ASSERT_TRUE(!stats.is_finite());
    // Valid values are 1.0 and 3.0 -> min=1, max=3, mean=2, var=((1-2)^2+(3-2)^2)/2 = 1.0
    ASSERT_NEAR(stats.min_val, 1.0f, 1e-5f);
    ASSERT_NEAR(stats.max_val, 3.0f, 1e-5f);
    ASSERT_NEAR(stats.mean, 2.0f, 1e-5f);
    ASSERT_NEAR(stats.variance, 1.0f, 1e-5f);
}
