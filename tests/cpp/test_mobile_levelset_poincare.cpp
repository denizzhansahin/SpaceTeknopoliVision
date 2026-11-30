// tests/cpp/test_mobile_levelset_poincare.cpp
#include "test_framework.hpp"
#include "stv/hal/mobile_soc_engine.hpp"
#include "stv/imaging/level_set_pde.hpp"
#include "stv/nn/hyperbolic_poincare.hpp"
#include <cmath>
#include <vector>

using namespace stv::hal;
using namespace stv::imaging;
using namespace stv::nn;

STV_TEST(MobileSoC, VendorDetectionAndCapabilities) {
    auto& engine = MobileSoCComputeEngine::instance();

    // 1. Apple Silicon Profile
    engine.initialize(MobileSoCVendor::APPLE_SILICON);
    const auto& p_apple = engine.profile();
    ASSERT_EQ(p_apple.subgroup_wavefront_size, 32U);
    ASSERT_TRUE(p_apple.supports_dynamic_caching);
    ASSERT_TRUE(p_apple.supports_subgroup_matrix_fp16);
    ASSERT_TRUE(p_apple.is_unified_memory_architecture);

    // 2. Qualcomm Adreno Profile
    engine.initialize(MobileSoCVendor::QUALCOMM_ADRENO);
    const auto& p_adreno = engine.profile();
    ASSERT_EQ(p_adreno.subgroup_wavefront_size, 64U);
    ASSERT_TRUE(p_adreno.supports_variable_rate_shading);

    // 3. ARM Mali / Immortalis Profile
    engine.initialize(MobileSoCVendor::ARM_MALI_IMMORTALIS);
    const auto& p_mali = engine.profile();
    ASSERT_EQ(p_mali.on_chip_tile_memory_kb, 32UL);

    // 4. Samsung Xclipse (AMD RDNA) Profile
    engine.initialize(MobileSoCVendor::SAMSUNG_XCLIPSE_RDNA);
    const auto& p_xclipse = engine.profile();
    ASSERT_EQ(p_xclipse.subgroup_wavefront_size, 32U);
    ASSERT_TRUE(p_xclipse.supports_variable_rate_shading);
}

STV_TEST(MobileSoC, TiledGEMMFP16Consistency) {
    auto& engine = MobileSoCComputeEngine::instance();
    engine.initialize(MobileSoCVendor::APPLE_SILICON);

    const size_t M = 16, N = 16, K = 16;
    std::vector<float> A(M * K), B(K * N), C(M * N, 0.0f), C_ref(M * N, 0.0f);

    for (size_t i = 0; i < M * K; ++i) A[i] = static_cast<float>(i % 7) * 0.2f - 0.5f;
    for (size_t i = 0; i < K * N; ++i) B[i] = static_cast<float>(i % 5) * 0.3f - 0.4f;

    // Reference naive multiplication
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) sum += A[i * K + k] * B[k * N + j];
            C_ref[i * N + j] = sum;
        }
    }

    engine.execute_optimized_gemm_fp16(A.data(), B.data(), C.data(), M, N, K);

    for (size_t i = 0; i < M * N; ++i) {
        ASSERT_NEAR(C[i], C_ref[i], 1e-4f);
    }
}

STV_TEST(MobileSoC, VariableRateShadingMaskGeneration) {
    auto& engine = MobileSoCComputeEngine::instance();
    engine.initialize(MobileSoCVendor::QUALCOMM_ADRENO);

    const size_t H = 4, W = 4;
    // Top 2x2 tile is completely flat (0.5f) -> low variance -> VRS Rate 2
    // Bottom 2x2 tile has sharp contrast (0.0f vs 5.0f) -> high variance -> VRS Rate 1
    float feature_map[16] = {
        0.5f, 0.5f, 0.5f, 0.5f,
        0.5f, 0.5f, 0.5f, 0.5f,
        0.0f, 5.0f, 0.0f, 5.0f,
        5.0f, 0.0f, 5.0f, 0.0f
    };
    uint8_t vrs_mask[16] = {0};

    engine.generate_vrs_execution_mask(feature_map, vrs_mask, H, W, 0.05f);

    // Top-left 2x2 tile should be rate 2
    ASSERT_EQ(vrs_mask[0], 2);
    ASSERT_EQ(vrs_mask[1], 2);
    ASSERT_EQ(vrs_mask[4], 2);
    ASSERT_EQ(vrs_mask[5], 2);

    // Bottom-left 2x2 tile should be rate 1 (full rate on detail)
    ASSERT_EQ(vrs_mask[8], 1);
    ASSERT_EQ(vrs_mask[9], 1);
    ASSERT_EQ(vrs_mask[12], 1);
    ASSERT_EQ(vrs_mask[13], 1);
}

STV_TEST(LevelSetPDE, SignedDistanceFunctionInitialization) {
    LevelSetPDESolver solver;
    const size_t H = 6, W = 6;
    uint8_t mask[36] = {0};
    // Central 2x2 region set to 1
    mask[2 * W + 2] = 1; mask[2 * W + 3] = 1;
    mask[3 * W + 2] = 1; mask[3 * W + 3] = 1;

    float phi[36] = {0.0f};
    solver.initialize_sdf_from_mask(mask, phi, H, W);

    // Inside region must have phi < 0
    ASSERT_TRUE(phi[2 * W + 2] < 0.0f);
    ASSERT_TRUE(phi[3 * W + 3] < 0.0f);
    // Outside boundary must have phi > 0
    ASSERT_TRUE(phi[0] > 0.0f);
    ASSERT_TRUE(phi[5 * W + 5] > 0.0f);
}

STV_TEST(LevelSetPDE, EdgeStoppingFunctionImpulse) {
    LevelSetPDESolver solver;
    const size_t H = 5, W = 5;
    // Flat image with a sharp edge between column 2 and 3
    float img[25] = {
        0.0f, 0.0f, 0.0f, 5.0f, 5.0f,
        0.0f, 0.0f, 0.0f, 5.0f, 5.0f,
        0.0f, 0.0f, 0.0f, 5.0f, 5.0f,
        0.0f, 0.0f, 0.0f, 5.0f, 5.0f,
        0.0f, 0.0f, 0.0f, 5.0f, 5.0f
    };
    float g[25] = {0.0f};
    solver.compute_edge_stopping_function(img, g, H, W);

    // Flat region has low gradient -> g(I) ≈ 1.0
    ASSERT_TRUE(g[2 * W + 1] > 0.90f);
    // Boundary region has sharp gradient -> g(I) stops contour evolution (g < 0.50)
    ASSERT_TRUE(g[2 * W + 2] < 0.50f);
}

STV_TEST(PoincareManifold, ProjectToBallAndInteriorGuarantee) {
    PoincareManifoldEngine engine(1.0f);

    float pt[3] = { 2.5f, -3.0f, 4.0f };
    engine.project_to_ball(pt, 3);

    float norm_sq = pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2];
    float norm = std::sqrt(norm_sq);

    // Strict boundary condition: ||x|| < 1.0 - 1e-5
    ASSERT_TRUE(norm < (1.0f - 1e-6f));
}

STV_TEST(PoincareManifold, MobiusAdditionAndGeodesicMetric) {
    PoincareManifoldEngine engine(1.0f);

    float u[3] = { 0.2f, -0.3f, 0.1f };
    float v[3] = { -0.1f, 0.4f, 0.2f };
    float zero[3] = { 0.0f, 0.0f, 0.0f };

    // 1. Distance to self is zero: d_B(u, u) == 0
    float dist_self = engine.compute_geodesic_distance(u, u, 3);
    ASSERT_NEAR(dist_self, 0.0f, 1e-5f);

    // 2. Geodesic distance is symmetric: d_B(u, v) == d_B(v, u)
    float d_uv = engine.compute_geodesic_distance(u, v, 3);
    float d_vu = engine.compute_geodesic_distance(v, u, 3);
    ASSERT_TRUE(d_uv > 0.0f);
    ASSERT_NEAR(d_uv, d_vu, 1e-5f);

    // 3. Mobius addition with zero: 0 ⊕ v == v
    float res[3] = { 0.0f };
    engine.mobius_add(zero, v, res, 3);
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(res[i], v[i], 1e-5f);
    }
}
