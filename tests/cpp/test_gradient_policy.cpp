#include "test_framework.hpp"
#include "stv/vision/graph/operator_descriptor.hpp"

using namespace stv::vision::graph;

STV_TEST(GradientPolicyTest, EnumValuesAndNames) {
    ASSERT_EQ(gradient_policy_name(GradientPolicy::None), "None");
    ASSERT_EQ(gradient_policy_name(GradientPolicy::NativeAutograd), "NativeAutograd");
    ASSERT_EQ(gradient_policy_name(GradientPolicy::CustomBackward), "CustomBackward");
    ASSERT_EQ(gradient_policy_name(GradientPolicy::Surrogate), "Surrogate");
    ASSERT_EQ(gradient_policy_name(GradientPolicy::StraightThrough), "StraightThrough");
}

STV_TEST(GradientPolicyTest, OperatorDescriptorValidation) {
    OperatorDescriptor diff_desc{
        .stable_id = "stv.cv.diff_bilinear_resize.v1",
        .api_version = 1,
        .state_kind = StateKind::Stateless,
        .gradient_policy = GradientPolicy::NativeAutograd,
        .determinism = Determinism::Deterministic,
        .supports_strides = true,
        .mutates_input = false,
        .supports_empty_input = false,
        .supports_batch = true,
        .needs_scratch = false,
        .estimated_fixed_scratch_bytes = 0,
        .description = "Differentiable bilinear grid sampling",
        .category = "DifferentiableCV"
    };

    ASSERT_TRUE(diff_desc.is_valid());
    ASSERT_EQ(static_cast<uint8_t>(diff_desc.gradient_policy), static_cast<uint8_t>(GradientPolicy::NativeAutograd));
    ASSERT_TRUE(diff_desc.supports_batch);
}

STV_TEST(GradientPolicyTest, Rule8NonDifferentiableGuard) {
    // Non-differentiable classical operator
    OperatorDescriptor non_diff_desc{
        .stable_id = "stv.cv.canny_scharr_edge.v1",
        .api_version = 1,
        .state_kind = StateKind::Stateless,
        .gradient_policy = GradientPolicy::None,
        .determinism = Determinism::Deterministic,
        .supports_strides = true,
        .mutates_input = false,
        .supports_empty_input = false,
        .supports_batch = false,
        .needs_scratch = true,
        .estimated_fixed_scratch_bytes = 1024 * 1024,
        .description = "Canny-Scharr classical edge detector",
        .category = "Edge"
    };

    ASSERT_TRUE(non_diff_desc.is_valid());
    // Rule 8: Gradient policy must explicitly be None
    ASSERT_EQ(static_cast<uint8_t>(non_diff_desc.gradient_policy), static_cast<uint8_t>(GradientPolicy::None));
    ASSERT_NE(static_cast<uint8_t>(non_diff_desc.gradient_policy), static_cast<uint8_t>(GradientPolicy::NativeAutograd));
}

