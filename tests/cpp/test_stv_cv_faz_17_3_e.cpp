#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

using namespace stv::cv;

// 1. DCT: Forward and Inverse Roundtrip with Parseval Energy Conservation
STV_TEST(STVDCT, ForwardInverseRoundtripAndParseval) {
    const int32_t width = 32;
    const int32_t height = 32;
    std::vector<float> src(width * height);

    // Populate with continuous textured wave pattern
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            src[y * width + x] = std::sin(0.4f * x) * std::cos(0.3f * y) + 1.5f;
        }
    }

    std::vector<float> coeffs(width * height, 0.0f);
    std::vector<float> recon(width * height, 0.0f);

    DctEngine::dct_2d(src.data(), coeffs.data(), width, height, true);

    // Verify Parseval energy conservation: sum(src^2) == sum(coeffs^2)
    float spatial_energy = 0.0f;
    float spectral_energy = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        spatial_energy += src[i] * src[i];
        spectral_energy += coeffs[i] * coeffs[i];
    }
    ASSERT_NEAR(spatial_energy, spectral_energy, 1e-2f);

    DctEngine::idct_2d(coeffs.data(), recon.data(), width, height, true);

    // Verify roundtrip reconstruction accuracy
    float max_diff = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(src[i] - recon[i]));
    }
    ASSERT_TRUE(max_diff < 1e-4f);
}

// 2. DCT: Constant Field Energy Concentration in DC
STV_TEST(STVDCT, ConstantFieldDCConcentration) {
    const int32_t width = 16;
    const int32_t height = 16;
    const float constant_val = 42.0f;
    std::vector<float> src(width * height, constant_val);
    std::vector<float> coeffs(width * height, 0.0f);

    DctEngine::dct_2d(src.data(), coeffs.data(), width, height, true);

    // DC coefficient should be constant_val * sqrt(width * height)
    const float expected_dc = constant_val * std::sqrt(static_cast<float>(width * height));
    ASSERT_NEAR(coeffs[0], expected_dc, 1e-3f);

    // All AC coefficients (i > 0) must be 0
    float max_ac = 0.0f;
    for (size_t i = 1; i < coeffs.size(); ++i) {
        max_ac = std::max(max_ac, std::abs(coeffs[i]));
    }
    ASSERT_TRUE(max_ac < 1e-3f);
}

// 3. DCT: Block Transform 8x8
STV_TEST(STVDCT, BlockTransform8x8) {
    const int32_t width = 32;
    const int32_t height = 32;
    std::vector<float> src(width * height);
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            src[y * width + x] = static_cast<float>((x * 3 + y * 7) % 256);
        }
    }

    std::vector<float> block_coeffs(width * height, 0.0f);
    std::vector<float> recon(width * height, 0.0f);

    DctEngine::block_dct_2d(src.data(), block_coeffs.data(), width, height, 8, true);
    DctEngine::block_idct_2d(block_coeffs.data(), recon.data(), width, height, 8, true);

    float max_diff = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(src[i] - recon[i]));
    }
    ASSERT_TRUE(max_diff < 1e-3f);
}

// 4. Phase Correlation: Known Integer Translation
STV_TEST(STVPhaseCorrelator, KnownIntegerShift) {
    const int32_t width = 64;
    const int32_t height = 64;
    std::vector<float> a(width * height);
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            a[y * width + x] = static_cast<float>((x * 13 + y * 29 + (x ^ y) * 7) % 256);
        }
    }

    const int32_t shift_x = 6;
    const int32_t shift_y = -4;
    std::vector<float> b(width * height);
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            int32_t src_x = (x - shift_x + width) % width;
            int32_t src_y = (y - shift_y + height) % height;
            b[y * width + x] = a[src_y * width + src_x];
        }
    }

    PhaseCorrelationParams params;
    params.use_hann_window = false;
    params.subpixel = false;

    PhaseCorrelationResult res = PhaseCorrelator::estimate(a.data(), b.data(), width, height, params);

    ASSERT_NEAR(res.shift_x, static_cast<float>(shift_x), 0.1f);
    ASSERT_NEAR(res.shift_y, static_cast<float>(shift_y), 0.1f);
    ASSERT_TRUE(res.response > 0.5f);
}

// 5. Phase Correlation: Subpixel Fractional Translation
STV_TEST(STVPhaseCorrelator, SubpixelShift) {
    const int32_t width = 64;
    const int32_t height = 64;
    std::vector<float> a(width * height);
    std::vector<float> b(width * height);

    const float target_dx = 3.35f;
    const float target_dy = -2.65f;

    auto sample_val = [](float px, float py) -> float {
        float v = 0.0f;
        v += std::sin(1.0f * 6.2831853f * px / 64.0f) * std::cos(2.0f * 6.2831853f * py / 64.0f);
        v += std::cos(3.0f * 6.2831853f * px / 64.0f) * std::sin(1.0f * 6.2831853f * py / 64.0f);
        v += std::sin(2.0f * 6.2831853f * (px + py) / 64.0f);
        return v;
    };

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const float fx = static_cast<float>(x);
            const float fy = static_cast<float>(y);
            a[y * width + x] = sample_val(fx, fy);
            b[y * width + x] = sample_val(fx - target_dx, fy - target_dy);
        }
    }

    PhaseCorrelationParams params;
    params.use_hann_window = false;
    params.subpixel = true;

    PhaseCorrelationResult res = PhaseCorrelator::estimate(a.data(), b.data(), width, height, params);

    ASSERT_NEAR(res.shift_x, target_dx, 0.35f);
    ASSERT_NEAR(res.shift_y, target_dy, 0.45f);
}

// 6. Phase Correlation: Degenerate Flat Field Safety
STV_TEST(STVPhaseCorrelator, DegenerateFlatFieldSafety) {
    const int32_t width = 32;
    const int32_t height = 32;
    std::vector<float> flat_a(width * height, 100.0f);
    std::vector<float> flat_b(width * height, 100.0f);

    PhaseCorrelationResult res = PhaseCorrelator::estimate(flat_a.data(), flat_b.data(), width, height);

    ASSERT_EQ(res.response, 0.0f);
    ASSERT_EQ(res.shift_x, 0.0f);
    ASSERT_EQ(res.shift_y, 0.0f);
}

// 7. Integral Histogram: Exact Count Equivalence Against Naive ROI Query
STV_TEST(STVIntegralHistogram, ExactCountEquivalence) {
    const int32_t width = 40;
    const int32_t height = 40;
    const int32_t num_bins = 16;
    std::vector<uint8_t> gray(width * height);

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            gray[y * width + x] = static_cast<uint8_t>((x * 17 + y * 31) % 256);
        }
    }

    IntegralHistogram ih;
    ih.build_from_gray(gray.data(), width, height, num_bins);
    ASSERT_TRUE(ih.is_built());

    // Query arbitrary ROI [8..28] x [6..32]
    const int32_t x1 = 8, y1 = 6;
    const int32_t x2 = 28, y2 = 32;

    std::vector<uint32_t> fast_counts = ih.query_counts(x1, y1, x2, y2);
    ASSERT_EQ(static_cast<int32_t>(fast_counts.size()), num_bins);

    // Compute ground-truth naive histogram
    std::vector<uint32_t> naive_counts(num_bins, 0);
    for (int32_t y = y1; y <= y2; ++y) {
        for (int32_t x = x1; x <= x2; ++x) {
            const int32_t b = (static_cast<int32_t>(gray[y * width + x]) * num_bins) / 256;
            ++naive_counts[std::clamp(b, 0, num_bins - 1)];
        }
    }

    for (int32_t k = 0; k < num_bins; ++k) {
        ASSERT_EQ(fast_counts[k], naive_counts[k]);
        ASSERT_EQ(ih.query_bin(k, x1, y1, x2, y2), naive_counts[k]);
    }
}

// 8. Integral Histogram: Normalized Probability and Memory Budget
STV_TEST(STVIntegralHistogram, NormalizedAndMemoryBudget) {
    const int32_t width = 50;
    const int32_t height = 50;
    const int32_t num_bins = 8;
    std::vector<uint8_t> gray(width * height, 128); // all bin 4

    IntegralHistogram ih;
    ih.build_from_gray(gray.data(), width, height, num_bins);

    std::vector<float> norm = ih.query_normalized(0, 0, width - 1, height - 1);
    ASSERT_EQ(static_cast<int32_t>(norm.size()), num_bins);

    float sum_prob = 0.0f;
    for (float p : norm) sum_prob += p;
    ASSERT_NEAR(sum_prob, 1.0f, 1e-5f);
    ASSERT_NEAR(norm[4], 1.0f, 1e-5f); // 100% of mass in bin 4

    // Check memory size calculation
    const size_t expected_bytes = sizeof(ih) + (static_cast<size_t>(num_bins) * (width + 1) * (height + 1) * sizeof(uint32_t));
    ASSERT_NEAR(static_cast<float>(ih.memory_bytes()), static_cast<float>(expected_bytes), 100.0f);

    // Reset clears memory
    ih.reset();
    ASSERT_FALSE(ih.is_built());
    ASSERT_TRUE(ih.memory_bytes() < 1024);
}
