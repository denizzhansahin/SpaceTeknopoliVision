// tests/cpp/test_cudnn_accelerator.cpp
#include "test_framework.hpp"
#include <stv/hal/cudnn_accelerator.hpp>
#include <cmath>
#include <vector>

using namespace stv::hal;

STV_TEST(CuDNNAccelerator, BackendDetectionAndActivationPrimitives) {
    // 1. Backend initialization and identification
    CuDNNAccelerator accel;
    std::string name = CuDNNAccelerator::get_backend_name();
    ASSERT_TRUE(!name.empty());

    // 2. Activation dispatcher: SiLU (Swish: x / (1 + e^-x))
    std::vector<float> values = {-2.0f, 0.0f, 2.0f};
    CuDNNAccelerator::apply_activation(values.data(), values.size(), CuDNNActivationType::SiLU);

    // At x=0: SiLU(0) = 0.0
    ASSERT_NEAR(values[1], 0.0f, 1e-5f);
    // At x=2: SiLU(2) = 2.0 / (1 + e^-2) ~ 1.761594
    const float expected_silu_2 = 2.0f / (1.0f + std::exp(-2.0f));
    ASSERT_NEAR(values[2], expected_silu_2, 1e-4f);

    // 3. Activation dispatcher: ReLU
    std::vector<float> relu_vals = {-3.5f, 0.0f, 4.2f};
    CuDNNAccelerator::apply_activation(relu_vals.data(), relu_vals.size(), CuDNNActivationType::ReLU);
    ASSERT_NEAR(relu_vals[0], 0.0f, 1e-5f);
    ASSERT_NEAR(relu_vals[1], 0.0f, 1e-5f);
    ASSERT_NEAR(relu_vals[2], 4.2f, 1e-5f);
}

STV_TEST(CuDNNAccelerator, FusedConvBiasActivationExecution) {
    CuDNNAccelerator accel;

    // 1 Batch, 1 Input Channel, 5x5 Input Image
    CuDNNTensorShape in_shape{1, 1, 5, 5};
    std::vector<float> input(25, 1.0f); // All ones

    // 1 Output Channel, 3x3 Filter (Laplacian-like or center impulse)
    // 3x3 filter: center is 1.0, others 0.0
    std::vector<float> weight = {
        0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f
    };
    std::vector<float> bias = {0.5f}; // Bias = 0.5
    std::vector<float> output(25, 0.0f);

    CuDNNConvConfig cfg;
    cfg.pad_h = 1;
    cfg.pad_w = 1;
    cfg.stride_h = 1;
    cfg.stride_w = 1;
    cfg.activation = CuDNNActivationType::ReLU; // Conv + Bias + ReLU

    accel.conv2d_fused_bias_activation(
        input.data(),
        weight.data(),
        bias.data(),
        output.data(),
        in_shape,
        1, // out_channels
        3, // kernel_size
        cfg
    );

    // For interior pixel (e.g. index 2,2): output should be 1.0 * 1.0 + 0.5 = 1.5
    ASSERT_NEAR(output[2 * 5 + 2], 1.5f, 1e-4f);
    // Boundary pixel (0,0): center has 1.0, so 1.0 + 0.5 = 1.5
    ASSERT_NEAR(output[0], 1.5f, 1e-4f);
}

STV_TEST(CuDNNAccelerator, WinogradConvolutionEquivalence) {
    // 1 Batch, 1 Input Channel, 1 Output Channel, 4x4 Image
    const int32_t b = 1, ic = 1, oc = 1, h = 4, w = 4;
    std::vector<float> input(16, 2.0f);
    // 3x3 weight filter with sum = 9.0 (all 1.0)
    std::vector<float> weight(9, 1.0f);
    std::vector<float> output(16, 0.0f);

    CuDNNAccelerator::winograd_f2x2_3x3_convolution(
        input.data(),
        weight.data(),
        output.data(),
        b, ic, oc, h, w
    );

    // Center pixel (1, 1): all 9 neighbors are within 4x4 image, so 9 * 2.0 = 18.0
    ASSERT_NEAR(output[1 * 4 + 1], 18.0f, 1e-4f);
    // Center pixel (2, 2): all 9 neighbors are within 4x4 image, so 9 * 2.0 = 18.0
    ASSERT_NEAR(output[2 * 4 + 2], 18.0f, 1e-4f);
}
