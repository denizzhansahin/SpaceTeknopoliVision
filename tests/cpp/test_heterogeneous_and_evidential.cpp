// tests/cpp/test_heterogeneous_and_evidential.cpp
#include "test_framework.hpp"
#include "stv/hal/heterogeneous_engine.hpp"
#include "stv/nn/evidential_uncertainty.hpp"
#include <cmath>
#include <vector>

using namespace stv::hal;
using namespace stv::nn;

STV_TEST(HeterogeneousEngine, DefaultCPUSIMDInitAndCapabilities) {
    auto& engine = HeterogeneousComputeEngine::instance();
    engine.initialize(HeterogeneousBackendType::CPU_SIMD);

    const auto& caps = engine.get_capabilities();
    ASSERT_TRUE(!caps.device_name.empty());
    ASSERT_TRUE(caps.has_unified_memory);
    ASSERT_TRUE(caps.supports_fp16_compute);
    ASSERT_TRUE(caps.supports_int8_compute);
    ASSERT_TRUE(caps.peak_tflops_fp32 > 0.0f);
}

STV_TEST(HeterogeneousEngine, ZeroCopyMemoryAllocationAndFree) {
    auto& engine = HeterogeneousComputeEngine::instance();
    engine.initialize(HeterogeneousBackendType::CPU_SIMD);

    size_t count = 1024;
    size_t bytes = count * sizeof(float);
    float* ptr = static_cast<float*>(engine.allocate_zero_copy(bytes));
    ASSERT_TRUE(ptr != nullptr);

    // Verify 64-byte alignment for SIMD vector load/store
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    ASSERT_TRUE((addr % 64) == 0);

    for (size_t i = 0; i < count; ++i) {
        ptr[i] = static_cast<float>(i) * 0.5f;
    }
    for (size_t i = 0; i < count; ++i) {
        ASSERT_NEAR(ptr[i], static_cast<float>(i) * 0.5f, 1e-6f);
    }

    engine.free_zero_copy(ptr);
}

STV_TEST(HeterogeneousEngine, AsynchronousParallelPipeline) {
    auto& engine = HeterogeneousComputeEngine::instance();
    engine.initialize(HeterogeneousBackendType::CPU_SIMD);

    size_t batch = 4;
    size_t c = 2, h = 4, w = 4;
    size_t total = batch * c * h * w;

    std::vector<float> input(total);
    std::vector<float> output(total, 0.0f);

    for (size_t i = 0; i < total; ++i) {
        input[i] = static_cast<float>(i) * 0.25f + 1.0f;
    }

    engine.execute_parallel_pipeline(input.data(), output.data(), batch, c, h, w, 0.5f);

    for (size_t i = 0; i < total; ++i) {
        ASSERT_NEAR(output[i], input[i], 1e-5f);
    }
}

STV_TEST(EvidentialUncertainty, SubjectiveLogicBeliefConservation) {
    EvidentialUncertaintyEngine engine(0.35f);

    // Confident detection with sufficient evidence
    float logits[4] = { 4.0f, -0.5f, 8.0f, 1.0f };
    EvidentialResult res = engine.compute_uncertainty(logits, 4);

    ASSERT_EQ(res.probabilities.size(), 4UL);
    ASSERT_EQ(res.variances.size(), 4UL);
    ASSERT_EQ(res.predicted_class, 2); // 8.0f gives highest evidence
    ASSERT_FALSE(res.is_out_of_distribution);

    // Quality Gate 1: Subjective Logic Belief Conservation
    // sum(b_k) + u = 1.0
    float sum_b = 0.0f;
    for (size_t k = 0; k < 4; ++k) {
        float e_k = std::log1p(std::exp(logits[k]));
        float b_k = e_k / res.evidence_sum;
        sum_b += b_k;
    }
    float total_mass = sum_b + res.epistemic_uncertainty;
    ASSERT_NEAR(total_mass, 1.0f, 1e-5f);

    // Also probabilities sum to 1.0
    float sum_p = 0.0f;
    for (size_t k = 0; k < 4; ++k) {
        sum_p += res.probabilities[k];
    }
    ASSERT_NEAR(sum_p, 1.0f, 1e-5f);
}

STV_TEST(EvidentialUncertainty, HighEvidenceCertaintyConvergence) {
    EvidentialUncertaintyEngine engine(0.35f);

    // Highly confident detection on class 1
    float logits[3] = { -5.0f, 60.0f, -5.0f };
    EvidentialResult res = engine.compute_uncertainty(logits, 3);

    ASSERT_EQ(res.predicted_class, 1);
    ASSERT_TRUE(res.probabilities[1] > 0.95f);
    // Epistemic uncertainty mass u = K / S should be nearly zero
    ASSERT_TRUE(res.epistemic_uncertainty < 0.10f);
    ASSERT_FALSE(res.is_out_of_distribution);
}

STV_TEST(EvidentialUncertainty, ZeroEvidenceOODRejection) {
    EvidentialUncertaintyEngine engine(0.35f);

    // Unseen / Out-of-Distribution object or dark noise: all logits negative
    float logits[3] = { -20.0f, -20.0f, -20.0f };
    EvidentialResult res = engine.compute_uncertainty(logits, 3);

    // Evidence e_k ≈ 0 -> alpha_k ≈ 1.0 -> S ≈ 3.0 -> u ≈ 3 / 3 = 1.0
    ASSERT_TRUE(res.epistemic_uncertainty > 0.95f);
    ASSERT_TRUE(res.is_out_of_distribution);
}
