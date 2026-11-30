// tests/cpp/test_feature_fusion.cpp
#include "test_framework.hpp"
#include "stv/nn/cv_feature_adapter.hpp"

#include <vector>
#include <cmath>

using namespace stv::nn;

STV_TEST(FeatureFusion, ZeroAlphaPreservesDeepFeatures) {
    CVFeatureAdapterKernel adapter(0.0f); // Default zero-init

    const size_t n = 16;
    std::vector<float> f_in(n, 2.5f);
    std::vector<float> c_in(n, 10.0f);
    std::vector<float> gate(n, 0.9f);
    std::vector<float> f_out(n, 0.0f);

    adapter.fuse_elementwise(f_in.data(), c_in.data(), gate.data(), f_out.data(), n);

    // With alpha=0.0, f_out must be strictly identical to f_in
    for (size_t i = 0; i < n; ++i) {
        ASSERT_NEAR(f_out[i], 2.5f, 1e-6f);
    }
}

STV_TEST(FeatureFusion, GatedFusionNumericalAccuracy) {
    CVFeatureAdapterKernel adapter(0.5f); // Enabled with alpha=0.5

    const size_t n = 4;
    std::vector<float> f_in = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> c_in = {2.0f, 4.0f, 6.0f, 8.0f};
    std::vector<float> gate = {0.5f, 0.5f, 1.0f, 0.0f};
    std::vector<float> f_out(n, 0.0f);

    // Expected:
    // i=0: 1.0 + 0.5 * (0.5 * 2.0) = 1.0 + 0.5 = 1.5
    // i=1: 2.0 + 0.5 * (0.5 * 4.0) = 2.0 + 1.0 = 3.0
    // i=2: 3.0 + 0.5 * (1.0 * 6.0) = 3.0 + 3.0 = 6.0
    // i=3: 4.0 + 0.5 * (0.0 * 8.0) = 4.0 + 0.0 = 4.0
    adapter.fuse_elementwise(f_in.data(), c_in.data(), gate.data(), f_out.data(), n);

    ASSERT_NEAR(f_out[0], 1.5f, 1e-5f);
    ASSERT_NEAR(f_out[1], 3.0f, 1e-5f);
    ASSERT_NEAR(f_out[2], 6.0f, 1e-5f);
    ASSERT_NEAR(f_out[3], 4.0f, 1e-5f);
}

STV_TEST(FeatureFusion, SigmoidGateComputation) {
    std::vector<float> logits = {-30.0f, 0.0f, 30.0f};
    std::vector<float> gates(3, 0.0f);

    CVFeatureAdapterKernel::compute_sigmoid_gate(logits.data(), gates.data(), 3);

    ASSERT_NEAR(gates[0], 0.0f, 1e-5f);
    ASSERT_NEAR(gates[1], 0.5f, 1e-5f);
    ASSERT_NEAR(gates[2], 1.0f, 1e-5f);
}

STV_TEST(FeatureFusion, ShapeDescriptorsIdealCircle) {
    const float r = 10.0f;
    const float area = static_cast<float>(M_PI) * r * r;
    const float perimeter = static_cast<float>(2.0 * M_PI) * r;
    const float hull_area = area;
    const float lambda_max = 5.0f;
    const float lambda_min = 5.0f;

    auto desc = ShapeDescriptors::compute(area, perimeter, hull_area, lambda_max, lambda_min);

    // Compactness of circle = 4*pi*A / P^2 = 4*pi*(pi*r^2) / (4*pi^2*r^2) = 1.0
    ASSERT_NEAR(desc.compactness, 1.0f, 1e-4f);
    ASSERT_NEAR(desc.fill_ratio, 1.0f, 1e-4f);
    ASSERT_NEAR(desc.elongation, 1.0f, 1e-4f);
}

STV_TEST(FeatureFusion, ShapeDescriptorsElongatedLine) {
    // Highly elongated shape (length=100, width=2)
    const float area = 200.0f;
    const float perimeter = 204.0f;
    const float hull_area = 200.0f;
    const float lambda_max = 100.0f;
    const float lambda_min = 1.0f;

    auto desc = ShapeDescriptors::compute(area, perimeter, hull_area, lambda_max, lambda_min);

    // Elongation >> 1.0
    ASSERT_TRUE(desc.elongation > 50.0f);
    // Compactness of line is small: 4*pi*200 / (204^2) = 2513 / 41616 ≈ 0.06
    ASSERT_TRUE(desc.compactness < 0.15f);
}
