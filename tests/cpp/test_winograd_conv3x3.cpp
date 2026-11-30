// tests/cpp/test_winograd_conv3x3.cpp
#include "test_framework.hpp"
#include "stv/nn/winograd_conv3x3.hpp"
#include <cmath>
#include <vector>

using namespace stv::nn::winograd;

STV_TEST(WinogradConv, SingleTileEquivalence) {
    // 4x4 spatial input patch d
    const float d[16] = {
        1.0f,  2.0f,  3.0f,  1.0f,
        0.5f,  1.5f,  2.0f,  0.5f,
        2.0f,  0.0f,  1.0f,  3.0f,
        1.5f,  2.5f,  0.5f,  1.0f
    };

    // 3x3 spatial filter g
    const float g[9] = {
        0.2f,  0.5f, -0.1f,
        0.4f,  1.0f,  0.3f,
       -0.2f,  0.1f,  0.8f
    };

    // 1. Direct spatial convolution for central 2x2 output:
    // y[i, j] = sum_{r=0..2, s=0..2} d[i+r, j+s] * g[r, s]
    float direct_y[4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            float sum = 0.0f;
            for (int r = 0; r < 3; ++r) {
                for (int s = 0; s < 3; ++s) {
                    sum += d[(i + r) * 4 + (j + s)] * g[r * 3 + s];
                }
            }
            direct_y[i * 2 + j] = sum;
        }
    }

    // 2. Winograd F(2x2, 3x3) minimal filtering:
    float U[16];
    WinogradConv3x3Engine::transform_kernel_3x3_to_4x4(g, U);

    float V[16];
    WinogradConv3x3Engine::transform_input_tile_4x4(d, V);

    float M[16];
    for (int k = 0; k < 16; ++k) {
        M[k] = U[k] * V[k];
    }

    float winograd_y[4];
    WinogradConv3x3Engine::transform_output_tile_2x2(M, winograd_y, 0.0f);

    // Verify mathematical identity
    for (int k = 0; k < 4; ++k) {
        ASSERT_NEAR(winograd_y[k], direct_y[k], 1e-4f);
    }
}

STV_TEST(WinogradConv, MultiChannelForwardConsistency) {
    const int32_t C_in = 2;
    const int32_t C_out = 2;
    const int32_t H = 4;
    const int32_t W = 4;

    std::vector<float> input(C_in * H * W);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i + 1) * 0.1f;
    }

    std::vector<float> weights(C_out * C_in * 9);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (static_cast<int>(i % 5) - 2) * 0.25f;
    }

    std::vector<float> bias = {0.5f, -0.25f};

    // Transform weights offline
    auto U_weights = WinogradConv3x3Engine::precompute_weights_winograd(
        weights.data(), C_out, C_in
    );
    ASSERT_EQ(U_weights.size(), static_cast<size_t>(C_out * C_in * 16));

    // Winograd forward
    std::vector<float> winograd_out(C_out * H * W, 0.0f);
    WinogradConv3x3Engine::forward_winograd_f2x2_3x3(
        input.data(), U_weights.data(), bias.data(), winograd_out.data(),
        C_in, C_out, H, W
    );

    // Direct reference convolution with stride=1, pad=1
    std::vector<float> direct_out(C_out * H * W, 0.0f);
    for (int32_t k = 0; k < C_out; ++k) {
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < W; ++x) {
                float sum = bias[k];
                for (int32_t c = 0; c < C_in; ++c) {
                    const float* in_c = input.data() + c * H * W;
                    const float* g_kc = weights.data() + (k * C_in + c) * 9;
                    for (int32_t r = 0; r < 3; ++r) {
                        for (int32_t s = 0; s < 3; ++s) {
                            int32_t sy = y + r - 1;
                            int32_t sx = x + s - 1;
                            if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                                sum += in_c[sy * W + sx] * g_kc[r * 3 + s];
                            }
                        }
                    }
                }
                direct_out[k * H * W + y * W + x] = sum;
            }
        }
    }

    // Verify consistency
    for (size_t i = 0; i < direct_out.size(); ++i) {
        ASSERT_NEAR(winograd_out[i], direct_out[i], 1e-4f);
    }
}

STV_TEST(WinogradConv, PrecomputeWeightsNullptrSafety) {
    auto empty = WinogradConv3x3Engine::precompute_weights_winograd(nullptr, 4, 4);
    ASSERT_EQ(empty.size(), 0);

    const float g[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}; // Identity filter
    float U[16];
    WinogradConv3x3Engine::transform_kernel_3x3_to_4x4(g, U);
    ASSERT_NEAR(U[0], 1.0f, 1e-5f);
}
