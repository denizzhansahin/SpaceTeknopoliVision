#include "test_framework.hpp"
#include "stv/core/allocator.hpp"
#include "stv/core/tensor.hpp"
#include "stv/core/status.hpp"
#include "stv/core/numerical_stability.hpp"
#include "stv/vision/contracts/status.hpp"
#include "stv/cv/types.hpp"
#include "stv/security/parser_fuzzer.hpp"
#include "stv/hal/cpu_simd_ops.hpp"

#include <vector>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

using namespace stv::core;

STV_TEST(AllocatorHardeningTest, AlignUpAndOverflowGuards) {
    // Normal alignment
    ASSERT_EQ(STVAllocator::align_up(100, 64), 128);
    ASSERT_EQ(STVAllocator::align_up(64, 64), 64);
    ASSERT_EQ(STVAllocator::align_up(0, 64), 0);

    // Non-power-of-2 alignment rejected
    ASSERT_EQ(STVAllocator::align_up(100, 63), 0);
    ASSERT_EQ(STVAllocator::align_up(100, 0), 0);

    // Integer overflow protection
    size_t near_max = std::numeric_limits<size_t>::max() - 10;
    ASSERT_EQ(STVAllocator::align_up(near_max, 64), 0);

    // Astronomical allocation ceiling
    void* ptr_huge = STVAllocator::allocate_aligned(STVAllocator::kMaxSafeAllocation + 1024);
    ASSERT_TRUE(ptr_huge == nullptr);

    // 0-byte allocation returns nullptr
    void* ptr_zero = STVAllocator::allocate_aligned(0);
    ASSERT_TRUE(ptr_zero == nullptr);

    // Valid aligned allocation
    void* ptr_valid = STVAllocator::allocate_aligned(1024, 64);
    ASSERT_TRUE(ptr_valid != nullptr);
    ASSERT_TRUE(STVAllocator::is_aligned(ptr_valid, 64));
    STVAllocator::free_aligned(ptr_valid);
}

STV_TEST(ArenaPoolHardeningTest, CapacityAndScopedRollback) {
    constexpr size_t capacity = 4096;
    STVArenaPool pool(capacity, 64);
    ASSERT_EQ(pool.capacity(), capacity);
    ASSERT_EQ(pool.used_bytes(), 0);

    void* p1 = pool.allocate(512);
    ASSERT_TRUE(p1 != nullptr);
    ASSERT_TRUE(pool.used_bytes() >= 512);
    ASSERT_TRUE(pool.peak_used_bytes() >= 512);

    // Scoped rollback test
    size_t before_scope = pool.used_bytes();
    {
        STVArenaScope scope(pool);
        ASSERT_EQ(scope.watermark(), before_scope);
        void* p_scoped = pool.allocate(1024);
        ASSERT_TRUE(p_scoped != nullptr);
        ASSERT_TRUE(pool.used_bytes() > before_scope);
    }
    // Scope should have rolled back
    ASSERT_EQ(pool.used_bytes(), before_scope);

    // Over-allocation returns nullptr
    void* p_overflow = pool.allocate(capacity * 2);
    ASSERT_TRUE(p_overflow == nullptr);

    // Reset clears used bytes
    pool.reset();
    ASSERT_EQ(pool.used_bytes(), 0);
}

STV_TEST(TensorHardeningTest, ShapeValidationAndEmptyTensor) {
    // Negative dimension rejected
    STVTensor t_neg({1, -3, 224, 224});
    ASSERT_TRUE(t_neg.empty());
    ASSERT_EQ(t_neg.numel(), 0);
    ASSERT_TRUE(t_neg.raw_data() == nullptr);

    // Rank > 8 rejected
    STVTensor t_high_rank({1, 1, 1, 1, 1, 1, 1, 1, 1});
    ASSERT_TRUE(t_high_rank.empty());

    // Multiplication overflow rejected
    STVTensor t_overflow({1000000000LL, 1000000000LL, 1000000000LL});
    ASSERT_TRUE(t_overflow.empty());

    // Zero-element empty tensor safely supported
    STVTensor t_empty({0, 3, 224, 224});
    ASSERT_TRUE(t_empty.empty());
    ASSERT_EQ(t_empty.numel(), 0);
    ASSERT_EQ(t_empty.total_bytes(), 0);
    ASSERT_TRUE(t_empty.raw_data() == nullptr);

    // Safe operations on empty tensor (must not crash)
    t_empty.zero_();
    t_empty.fill_(5.0f);
    STVTensor t_empty_clone = t_empty.clone();
    ASSERT_TRUE(t_empty_clone.empty());

    // Bounds-checked element access
    STVTensor t_valid({2, 3, 4}, DataType::kFloat32);
    ASSERT_FALSE(t_valid.empty());
    ASSERT_EQ(t_valid.numel(), 24);

    float* val_ptr = t_valid.at_checked<float>({1, 2, 3});
    ASSERT_TRUE(val_ptr != nullptr);
    *val_ptr = 42.0f;
    ASSERT_NEAR(*val_ptr, 42.0f, 1e-6);

    // Out-of-bounds indices return nullptr
    ASSERT_TRUE(t_valid.at_checked<float>({2, 0, 0}) == nullptr);
    ASSERT_TRUE(t_valid.at_checked<float>({-1, 0, 0}) == nullptr);
    ASSERT_TRUE(t_valid.at_checked<float>({0, 3, 0}) == nullptr);
    ASSERT_TRUE(t_valid.at_checked<float>({0, 0, 4}) == nullptr);
    ASSERT_TRUE(t_valid.at_checked<float>({0, 0}) == nullptr); // Wrong rank

    // Contiguous vs non-contiguous reshape
    STVTensor t_reshaped = t_valid.reshape({4, 6});
    ASSERT_EQ(t_reshaped.numel(), 24);
    ASSERT_TRUE(t_reshaped.is_contiguous());
}

STV_TEST(ImageViewHardeningTest, StrideValidationAndCheckedAccess) {
    std::vector<uint8_t> buffer(640 * 480 * 3, 128);
    stv::cv::ImageView<uint8_t> valid_view(buffer.data(), 640, 480, 640 * 3, 3);
    ASSERT_TRUE(valid_view.is_valid());
    ASSERT_FALSE(valid_view.empty());

    // Checked row access
    ASSERT_TRUE(valid_view.row_ptr_checked(0) != nullptr);
    ASSERT_TRUE(valid_view.row_ptr_checked(479) != nullptr);
    ASSERT_TRUE(valid_view.row_ptr_checked(-1) == nullptr);
    ASSERT_TRUE(valid_view.row_ptr_checked(480) == nullptr);

    // Checked pixel access
    ASSERT_TRUE(valid_view.at_checked(0, 0, 0) != nullptr);
    ASSERT_TRUE(valid_view.at_checked(639, 479, 2) != nullptr);
    ASSERT_TRUE(valid_view.at_checked(-1, 0, 0) == nullptr);
    ASSERT_TRUE(valid_view.at_checked(640, 0, 0) == nullptr);
    ASSERT_TRUE(valid_view.at_checked(0, 0, 3) == nullptr);

    // Sub-view bounds and overflow protection
    auto sub = valid_view.sub_view(10, 10, 100, 100);
    ASSERT_TRUE(sub.is_valid());
    ASSERT_EQ(sub.width, 100);
    ASSERT_EQ(sub.height, 100);

    // Out-of-bounds sub-view returns empty view
    auto bad_sub = valid_view.sub_view(600, 400, 100, 100);
    ASSERT_TRUE(bad_sub.empty());

    // Overlapping stride rejected
    stv::cv::ImageView<uint8_t> invalid_stride_view(buffer.data(), 640, 480, 100, 3);
    ASSERT_FALSE(invalid_stride_view.is_valid());

    // Negative dimensions rejected
    stv::cv::ImageView<uint8_t> neg_view(buffer.data(), -10, 480, 640 * 3, 3);
    ASSERT_FALSE(neg_view.is_valid());
}

STV_TEST(StatusAndResultHardeningTest, CodeMappingAndSTVResult) {
    // NumericFailure and UnsupportedFormat
    STVStatus s_num = STVStatus::NumericFailure("Determinant near zero");
    ASSERT_EQ(s_num.code(), StatusCode::kNumericFailure);
    ASSERT_FALSE(s_num.ok());

    STVStatus s_fmt = STVStatus::UnsupportedFormat("YUV420 planar not supported");
    ASSERT_EQ(s_fmt.code(), StatusCode::kUnsupportedFormat);
    ASSERT_FALSE(s_fmt.ok());

    // Conversion round-trip to stv::vision::Status
    stv::vision::Status v_num = stv::vision::Status::from_core_status(s_num);
    ASSERT_EQ(v_num.code, stv::vision::StatusCode::NumericFailure);

    STVStatus s_roundtrip = v_num.to_core_status();
    ASSERT_EQ(s_roundtrip.code(), StatusCode::kNumericFailure);

    // STVResult operations
    STVResult<int> res_ok(12345);
    ASSERT_TRUE(res_ok.ok());
    ASSERT_TRUE(res_ok.has_value());
    ASSERT_EQ(*res_ok, 12345);
    ASSERT_EQ(res_ok.value(), 12345);
    ASSERT_EQ(res_ok.value_or(99), 12345);

    STVResult<int> res_err(STVStatus::InvalidArgument("Bad input"));
    ASSERT_FALSE(res_err.ok());
    ASSERT_FALSE(res_err.has_value());
    ASSERT_EQ(res_err.error().code(), StatusCode::kInvalidArgument);
    ASSERT_EQ(res_err.value_or(99), 99);
}

STV_TEST(NumericalStabilityTest, SafeKernelsAndSimdParity) {
    // Safe div
    ASSERT_NEAR(NumericalStability::safe_div(10.0f, 2.0f), 5.0f, 1e-6);
    float div_zero = NumericalStability::safe_div(5.0f, 0.0f, 1e-5f);
    ASSERT_TRUE(std::isfinite(div_zero));
    ASSERT_NEAR(div_zero, 5.0f / 1e-5f, 1e-3);

    // Safe sqrt
    ASSERT_NEAR(NumericalStability::safe_sqrt(16.0f), 4.0f, 1e-6);
    ASSERT_NEAR(NumericalStability::safe_sqrt(-5.0f), 0.0f, 1e-6);

    // Safe log
    ASSERT_NEAR(NumericalStability::safe_log(1.0f), 0.0f, 1e-6);
    float log_zero = NumericalStability::safe_log(0.0f, 1e-6f);
    ASSERT_TRUE(std::isfinite(log_zero));

    // Safe Log-Sum-Exp on large values (standard exp would overflow to infinity)
    float large_vals[3] = {1000.0f, 1001.0f, 1002.0f};
    float lse = NumericalStability::safe_log_sum_exp(large_vals, 3);
    ASSERT_TRUE(std::isfinite(lse));
    // Analytic LSE: 1002 + log(exp(-2) + exp(-1) + exp(0)) = 1002 + log(0.1353 + 0.3678 + 1.0) = 1002 + 0.4075 = 1002.4075
    ASSERT_NEAR(lse, 1002.4075f, 1e-3);

    // Safe Softmax
    float sm_out[3] = {0};
    NumericalStability::safe_softmax(large_vals, sm_out, 3);
    ASSERT_TRUE(std::isfinite(sm_out[0]));
    ASSERT_TRUE(std::isfinite(sm_out[1]));
    ASSERT_TRUE(std::isfinite(sm_out[2]));
    float sm_sum = sm_out[0] + sm_out[1] + sm_out[2];
    ASSERT_NEAR(sm_sum, 1.0f, 1e-5);

    // NaN / Inf detection
    float clean_vals[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    ASSERT_FALSE(NumericalStability::has_nan_or_inf(clean_vals, 8));

    float dirty_vals[8] = {1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(), 4.0f, 5.0f, std::numeric_limits<float>::infinity(), 7.0f, 8.0f};
    ASSERT_TRUE(NumericalStability::has_nan_or_inf(dirty_vals, 8));

    // Float sanitization
    size_t cleaned = NumericalStability::sanitize_floats(dirty_vals, 8, 0.0f);
    ASSERT_EQ(cleaned, 2);
    ASSERT_FALSE(NumericalStability::has_nan_or_inf(dirty_vals, 8));
    ASSERT_NEAR(dirty_vals[2], 0.0f, 1e-6);
    ASSERT_NEAR(dirty_vals[5], 0.0f, 1e-6);

    // SIMD vs Scalar Parity (< 10^-6 precision delta)
    constexpr size_t kParityCount = 1024;
    std::vector<float> a(kParityCount);
    std::vector<float> b(kParityCount);
    std::vector<float> dst_simd(kParityCount, 0.0f);
    std::vector<float> dst_scalar(kParityCount, 0.0f);

    for (size_t i = 0; i < kParityCount; ++i) {
        a[i] = static_cast<float>(i) * 0.01f;
        b[i] = static_cast<float>(kParityCount - i) * 0.02f;
    }

    // FMA Parity
    stv::hal::cpu::simd_vector_fma_f32(dst_simd.data(), a.data(), b.data(), kParityCount);
    NumericalStability::scalar_vector_fma(dst_scalar.data(), a.data(), b.data(), kParityCount);

    for (size_t i = 0; i < kParityCount; ++i) {
        ASSERT_NEAR(dst_simd[i], dst_scalar[i], 1e-6);
    }

    // RMSNorm Parity
    std::vector<float> gamma(kParityCount, 1.25f);
    std::vector<float> norm_simd(kParityCount, 0.0f);
    std::vector<float> norm_scalar(kParityCount, 0.0f);

    stv::hal::cpu::simd_rmsnorm_f32(a.data(), gamma.data(), norm_simd.data(), kParityCount, 1e-5f);
    NumericalStability::scalar_rmsnorm(a.data(), gamma.data(), norm_scalar.data(), kParityCount, 1e-5f);

    for (size_t i = 0; i < kParityCount; ++i) {
        ASSERT_NEAR(norm_simd[i], norm_scalar[i], 1e-5);
    }
}

STV_TEST(FuzzingHardeningTest, AdversarialDescriptorsAndMutations) {
    using namespace stv::security;

    // Test 1000 adversarial mutations of binary header
    std::vector<uint8_t> base_header(32, 0);
    STVBinaryPacketHeader valid_hdr;
    valid_hdr.payload_size = 1024;
    std::memcpy(base_header.data(), &valid_hdr, sizeof(valid_hdr));

    MutationType mut_types[] = {
        MutationType::BIT_FLIP,
        MutationType::TRUNCATION,
        MutationType::OVERSIZED_LENGTH,
        MutationType::CORRUPTED_MAGIC,
        MutationType::UNSUPPORTED_VERSION,
        MutationType::NAN_INF_FLOATS
    };

    for (uint32_t seed = 0; seed < 1000; ++seed) {
        MutationType m = mut_types[seed % 6];
        std::vector<uint8_t> mutated = ParserFuzzer::mutate(base_header, m, seed);

        // Must never crash or cause undefined behavior
        STVStatus res = ParserFuzzer::validate_packet_header(mutated.data(), mutated.size());
        (void)res;
    }

    // Fuzz tensor descriptors
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int64_t> dist_dim(-100, 100000);

    for (int i = 0; i < 200; ++i) {
        std::vector<int64_t> shape;
        int rank = (i % 12); // Test ranks 0 to 11 (some > 8)
        for (int r = 0; r < rank; ++r) {
            shape.push_back(dist_dim(rng));
        }

        STVStatus status = ParserFuzzer::validate_tensor_descriptor(shape);
        // If valid, constructing STVTensor must succeed; if invalid, it must safely fail
        STVTensor t(shape);
        if (status.ok()) {
            if (t.numel() > 0) {
                ASSERT_FALSE(t.empty());
            }
        } else {
            ASSERT_TRUE(t.empty());
        }
    }
}
