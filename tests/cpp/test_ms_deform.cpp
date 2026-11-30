#include "test_framework.hpp"
#include <stv/nn/ms_deform_attn.hpp>
#include <stv/nn/model_config.hpp>
#include <stv/nn/aniso_stem.hpp>
#include <stv/nn/grds_conv.hpp>
#include <stv/nn/rope_2d.hpp>
#include <stv/nn/linear_attention.hpp>
#include <stv/nn/global_transformer.hpp>
#include <stv/nn/bifpn_neck.hpp>
#include <stv/nn/dual_heads.hpp>
#include <vector>
#include <numeric>
#include <iostream>

using namespace stv::nn;

STV_TEST(ModelConfig, CompoundScalingNanoToXLarge) {
    auto nano = STVNetConfig::get_variant("nano");
    ASSERT_EQ(nano.channels.size(), 5);
    ASSERT_EQ(nano.depths.size(), 4);
    ASSERT_EQ(nano.channels[0], 16);
    ASSERT_EQ(nano.channels[1], 32);
    ASSERT_EQ(nano.channels[2], 64);
    ASSERT_EQ(nano.channels[3], 128);
    ASSERT_EQ(nano.channels[4], 128);
    ASSERT_EQ(nano.neck_channels, 64);
    ASSERT_EQ(nano.proto_channels, 16);
    ASSERT_EQ(nano.num_queries, 100);

    auto small = STVNetConfig::get_variant("small");
    ASSERT_EQ(small.channels[0], 32);
    ASSERT_EQ(small.channels[1], 64);
    ASSERT_EQ(small.channels[2], 128);
    ASSERT_EQ(small.channels[3], 256);
    ASSERT_EQ(small.channels[4], 256);
    ASSERT_EQ(small.neck_channels, 128);
    ASSERT_EQ(small.num_queries, 300);

    auto large = STVNetConfig::get_variant("large");
    ASSERT_EQ(large.channels[0], 64);
    ASSERT_EQ(large.channels[1], 128);
    ASSERT_EQ(large.channels[2], 256);
    ASSERT_EQ(large.channels[3], 512);
    ASSERT_EQ(large.channels[4], 512);
    ASSERT_EQ(large.neck_channels, 256);
    ASSERT_EQ(large.num_queries, 300);

    auto small_plus = STVNetConfig::get_variant("small_plus");
    ASSERT_EQ(small_plus.channels[0], 32);
    ASSERT_EQ(small_plus.channels[1], 64);
    ASSERT_EQ(small_plus.channels[2], 144);
    ASSERT_EQ(small_plus.channels[3], 288);
    ASSERT_EQ(small_plus.channels[4], 288);
    ASSERT_EQ(small_plus.neck_channels, 144);
    ASSERT_EQ(small_plus.proto_channels, 36);
    ASSERT_EQ(small_plus.decoder_depth, 5);
}

STV_TEST(DeformAttn, SubpixelBilinearInterpolationKernel) {
    constexpr int64_t B = 1;
    constexpr int64_t M = 1;      // 1 head
    constexpr int64_t d_k = 4;    // head dim 4
    constexpr int64_t L = 1;      // 1 level
    constexpr int64_t K = 1;      // 1 point
    constexpr int64_t Q = 1;      // 1 query

    constexpr int64_t H = 4;
    constexpr int64_t W = 4;
    constexpr int64_t N_enc = H * W; // 16 tokens

    int64_t spatial_shapes[2] = {H, W};
    int64_t level_start[1] = {0};

    // Value tensor: [B, N_enc, M, d_k]
    std::vector<float> value(B * N_enc * M * d_k, 0.0f);
    // Fill each token with its spatial position
    for (int64_t y = 0; y < H; ++y) {
        for (int64_t x = 0; x < W; ++x) {
            int64_t idx = (y * W + x) * (M * d_k);
            for (int64_t d = 0; d < d_k; ++d) {
                value[idx + d] = static_cast<float>(y * 10.0f + x);
            }
        }
    }

    float sampling_locs[2] = {0.5f, 0.75f};
    float attn_weights[1] = {1.0f};
    float output[d_k] = {0.0f};

    ms_deform_attn_forward_cpu(
        value.data(),
        spatial_shapes,
        level_start,
        sampling_locs,
        attn_weights,
        output,
        B, N_enc, M, d_k,
        Q, L, K
    );

    // Theoretical bilinear value at (1.5, 2.5) -> 26.5
    for (int64_t d = 0; d < d_k; ++d) {
        ASSERT_NEAR(output[d], 26.5f, 1e-4f);
    }
}

STV_TEST(AnisoConv, StructuralReparameterizationCPlusPlus) {
    constexpr int64_t in_c = 2;
    constexpr int64_t out_c = 2;

    STVAnisoConv conv(in_c, out_c, 1);

    std::vector<float> w3x3(out_c * in_c * 9, 1.0f);
    std::vector<float> b3x3(out_c, 0.5f);

    std::vector<float> w1x3(out_c * in_c * 3, 2.0f);
    std::vector<float> b1x3(out_c, 0.2f);

    std::vector<float> w3x1(out_c * in_c * 3, 3.0f);
    std::vector<float> b3x1(out_c, 0.3f);

    std::vector<float> w1x1(out_c * in_c * 1, 4.0f);
    std::vector<float> b1x1(out_c, 0.4f);

    conv.fuse_branches(
        w3x3.data(), b3x3.data(),
        w1x3.data(), b1x3.data(),
        w3x1.data(), b3x1.data(),
        w1x1.data(), b1x1.data()
    );

    ASSERT_TRUE(conv.is_fused);
    // Bias sum: 0.5 + 0.2 + 0.3 + 0.4 = 1.4f
    ASSERT_NEAR(conv.fused_biases[0], 1.4f, 1e-5f);
    ASSERT_NEAR(conv.fused_biases[1], 1.4f, 1e-5f);

    // Center weight (index 4) should be: 3x3 (1.0) + 1x3 (2.0) + 3x1 (3.0) + 1x1 (4.0) = 10.0f
    ASSERT_NEAR(conv.fused_weights[4], 10.0f, 1e-5f);
    // Non-center corner weight (index 0): 3x3 only = 1.0f
    ASSERT_NEAR(conv.fused_weights[0], 1.0f, 1e-5f);
    // Middle horizontal weight (index 3): 3x3 (1.0) + 1x3 (2.0) = 3.0f
    ASSERT_NEAR(conv.fused_weights[3], 3.0f, 1e-5f);
    // Middle vertical weight (index 1): 3x3 (1.0) + 3x1 (3.0) = 4.0f
    ASSERT_NEAR(conv.fused_weights[1], 4.0f, 1e-5f);
}

STV_TEST(GRDS, DepthwiseReparameterizationCPlusPlus) {
    constexpr int64_t channels = 2;
    std::vector<float> w7(channels * 49, 1.0f);
    std::vector<float> b7(channels, 0.1f);
    std::vector<float> w5(channels * 25, 2.0f);
    std::vector<float> b5(channels, 0.2f);
    std::vector<float> w3(channels * 9, 3.0f);
    std::vector<float> b3(channels, 0.3f);
    std::vector<float> wid(channels, 10.0f);
    std::vector<float> bid(channels, 0.4f);

    std::vector<float> fused_w(channels * 49, 0.0f);
    std::vector<float> fused_b(channels, 0.0f);

    fuse_depthwise_7x7(
        channels,
        w7.data(), b7.data(),
        w5.data(), b5.data(),
        w3.data(), b3.data(),
        wid.data(), bid.data(),
        fused_w.data(), fused_b.data()
    );

    // Biases: 0.1 + 0.2 + 0.3 + 0.4 = 1.0f
    ASSERT_NEAR(fused_b[0], 1.0f, 1e-5f);

    // Center element of 7x7 (index 24):
    // w7 (1.0) + w5 (2.0) + w3 (3.0) + wid (10.0) = 16.0f
    ASSERT_NEAR(fused_w[24], 16.0f, 1e-5f);

    // Outer corner (index 0): 7x7 only -> 1.0f
    ASSERT_NEAR(fused_w[0], 1.0f, 1e-5f);
}

STV_TEST(RoPE2D, IsometryAndNormPreservation) {
    RotaryEmbedding2D rope(16);
    std::vector<float> vec = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
        1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f
    };

    float orig_norm_sq = 0.0f;
    for (float v : vec) orig_norm_sq += v * v;

    rope.rotate_vector(vec.data(), 12.5f, 34.2f);

    float rot_norm_sq = 0.0f;
    for (float v : vec) rot_norm_sq += v * v;

    // Unitary/Orthogonal rotation preserves Euclidean norm
    ASSERT_NEAR(orig_norm_sq, rot_norm_sq, 1e-4f);
}

STV_TEST(LinearAttention, ONComplexityExecution) {
    constexpr int64_t N = 64;
    constexpr int64_t d_k = 8;
    constexpr int64_t d_v = 8;

    std::vector<float> q(N * d_k, 0.5f);
    std::vector<float> k(N * d_k, 0.5f);
    std::vector<float> v(N * d_v, 1.0f);
    std::vector<float> out(N * d_v, 0.0f);

    focused_linear_attention_cpu(q.data(), k.data(), v.data(), out.data(), N, d_k, d_v, 2.0f);

    // With uniform values, output must be close to v value (1.0)
    for (int64_t i = 0; i < N * d_v; ++i) {
        ASSERT_NEAR(out[i], 1.0f, 1e-3f);
    }
}
