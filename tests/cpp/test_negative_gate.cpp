// tests/cpp/test_negative_gate.cpp
#include "test_framework.hpp"
#include "stv/hal/negative_gate.hpp"

#include <vector>
#include <chrono>
#include <random>
#include <cmath>

using namespace stv::core::hal;

STV_TEST(NegativeGate, AllNegativeLogitsRejection) {
    constexpr size_t count = 8400; // Q * K = 300 * 28 or 8400 points
    std::vector<float> logits(count, -5.0f); // prob = sigmoid(-5) = 0.00669 < 0.05

    auto stats = SIMDNegativeGate::evaluate_logit_manifold(logits.data(), count, 0.05f);

    ASSERT_TRUE(stats.is_rejected);
    ASSERT_EQ(stats.active_candidates, 0);
    ASSERT_NEAR(stats.max_logit, -5.0f, 1e-4);
    ASSERT_TRUE(stats.max_probability < 0.05f);
}

STV_TEST(NegativeGate, SinglePositiveCandidatePassthrough) {
    constexpr size_t count = 8400;
    std::vector<float> logits(count, -6.0f);
    // Inject a single strong detection candidate at index 1337
    logits[1337] = 2.5f; // prob = sigmoid(2.5) ~ 0.924

    auto stats = SIMDNegativeGate::evaluate_logit_manifold(logits.data(), count, 0.05f);

    ASSERT_FALSE(stats.is_rejected);
    ASSERT_EQ(stats.active_candidates, 1);
    ASSERT_NEAR(stats.max_logit, 2.5f, 1e-4);
    ASSERT_TRUE(stats.max_probability > 0.90f);
}

STV_TEST(NegativeGate, SIMDvsScalarConsistency) {
    constexpr size_t count = 1053; // Odd size testing scalar tail
    std::vector<float> logits(count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-10.0f, 5.0f);

    for (size_t i = 0; i < count; ++i) {
        logits[i] = dist(rng);
    }

    const float prob_thresh = 0.15f;
    const float logit_thresh = std::log(prob_thresh / (1.0f - prob_thresh));

    // Ground truth scalar loop
    float scalar_max = -30.0f;
    size_t scalar_active = 0;
    for (size_t i = 0; i < count; ++i) {
        if (logits[i] > scalar_max) scalar_max = logits[i];
        if (logits[i] > logit_thresh) scalar_active++;
    }
    bool scalar_rejected = (scalar_active == 0);

    // SIMD evaluation
    auto stats = SIMDNegativeGate::evaluate_logit_manifold(logits.data(), count, prob_thresh);

    ASSERT_EQ(stats.is_rejected, scalar_rejected);
    ASSERT_EQ(stats.active_candidates, scalar_active);
    ASSERT_NEAR(stats.max_logit, scalar_max, 1e-4);
}

STV_TEST(NegativeGate, LatencyBenchmark) {
    constexpr size_t count = 8400;
    std::vector<float> logits(count, -4.5f);

    auto t0 = std::chrono::high_resolution_clock::now();
    constexpr int iterations = 500;
    size_t dummy_accum = 0;

    for (int it = 0; it < iterations; ++it) {
        auto stats = SIMDNegativeGate::evaluate_logit_manifold(logits.data(), count, 0.05f);
        dummy_accum += stats.active_candidates;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    double avg_us = total_us / iterations;

    // Must execute in < 100 microseconds (0.10 ms) on modern hardware
    std::cout << "\n      [Benchmark Result] SIMDNegativeGate Latency for 8400 Logits: "
              << avg_us << " us (" << (avg_us / 1000.0) << " ms)\n";
    ASSERT_TRUE(avg_us < 100.0);
    ASSERT_EQ(dummy_accum, 0);
}
