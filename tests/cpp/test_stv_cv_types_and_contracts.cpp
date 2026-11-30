#include "test_framework.hpp"
#include "stv/cv/types.hpp"

#include <vector>
#include <numeric>
#include <algorithm>

using namespace stv::cv;

STV_TEST(STVCVContracts, ImageViewContiguousAndStrided) {
    const int32_t W = 8;
    const int32_t H = 6;
    const int32_t C = 3;

    // Contiguous buffer
    std::vector<uint8_t> contig_data(W * H * C);
    for (size_t i = 0; i < contig_data.size(); ++i) {
        contig_data[i] = static_cast<uint8_t>(i % 256);
    }

    ImageView<uint8_t> contig_view(
        contig_data.data(), W, H, C, PixelFormat::RGB888, ColorSpace::SRGB
    );

    ASSERT_FALSE(contig_view.empty());
    ASSERT_TRUE(contig_view.is_contiguous());
    ASSERT_EQ(contig_view.total_pixels(), static_cast<size_t>(W * H));
    ASSERT_EQ(contig_view.total_elements(), static_cast<size_t>(W * H * C));
    ASSERT_EQ(contig_view.stride_bytes, W * C * static_cast<int32_t>(sizeof(uint8_t)));

    // Element access check
    ASSERT_EQ(contig_view.at(0, 0, 0), contig_data[0]);
    ASSERT_EQ(contig_view.at(3, 2, 1), contig_data[(2 * W + 3) * C + 1]);

    // Strided buffer (padded pitch e.g. 64 bytes per row instead of W*C=24 bytes)
    const int32_t pitch_bytes = 64;
    std::vector<uint8_t> strided_data(pitch_bytes * H, 0);

    // Populate rows with known values
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            strided_data[y * pitch_bytes + x] = static_cast<uint8_t>(y * 10 + x);
        }
    }

    ImageView<uint8_t> strided_view(
        strided_data.data(), W, H, pitch_bytes, 1, PixelFormat::GRAY8, ColorSpace::LINEAR
    );

    ASSERT_FALSE(strided_view.is_contiguous());
    ASSERT_EQ(strided_view.stride_bytes, pitch_bytes);

    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            ASSERT_EQ(strided_view.at(x, y), static_cast<uint8_t>(y * 10 + x));
        }
    }
}

STV_TEST(STVCVContracts, ImageViewSubViewROI) {
    const int32_t W = 16, H = 16;
    std::vector<int32_t> matrix(W * H);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            matrix[y * W + x] = y * 100 + x;
        }
    }

    ImageView<int32_t> full_view(matrix.data(), W, H);

    // Crop a 4x4 sub-view at (x=4, y=6)
    auto roi = full_view.sub_view(4, 6, 4, 4);

    ASSERT_FALSE(roi.empty());
    ASSERT_EQ(roi.width, 4);
    ASSERT_EQ(roi.height, 4);
    ASSERT_EQ(roi.stride_bytes, full_view.stride_bytes);

    // Verify origin and internal coordinates
    ASSERT_EQ(roi.at(0, 0), 604);
    ASSERT_EQ(roi.at(3, 3), 907);

    // Out-of-bounds sub-view attempts must safely return empty view
    auto invalid_oob = full_view.sub_view(12, 12, 6, 6);
    ASSERT_TRUE(invalid_oob.empty());

    auto invalid_neg = full_view.sub_view(-1, 0, 4, 4);
    ASSERT_TRUE(invalid_neg.empty());
}

STV_TEST(STVCVContracts, KeyPointAndDMatchContracts) {
    KeyPoint kp(25.5f, 40.25f, 5.0f, 45.0f, 0.98f, 1, 0);

    ASSERT_NEAR(kp.x, 25.5f, 1e-5f);
    ASSERT_NEAR(kp.y, 40.25f, 1e-5f);
    ASSERT_NEAR(kp.size, 5.0f, 1e-5f);
    ASSERT_NEAR(kp.angle, 45.0f, 1e-5f);
    ASSERT_NEAR(kp.response, 0.98f, 1e-5f);
    ASSERT_EQ(kp.octave, 1);
    ASSERT_EQ(kp.class_id, 0);

    // DMatch sort order: lowest distance first
    std::vector<DMatch> matches = {
        DMatch(0, 10, 15.2f),
        DMatch(1, 14, 2.4f),
        DMatch(2, 5, 8.1f)
    };

    std::sort(matches.begin(), matches.end());

    ASSERT_EQ(matches[0].train_idx, 14);
    ASSERT_NEAR(matches[0].distance, 2.4f, 1e-5f);
    ASSERT_EQ(matches[1].train_idx, 5);
    ASSERT_EQ(matches[2].train_idx, 10);
}

STV_TEST(STVCVContracts, ScratchArenaBudgetAndAlignment) {
    alignas(64) uint8_t memory_pool[1024];
    ScratchArena arena(memory_pool, sizeof(memory_pool));

    ASSERT_EQ(arena.capacity(), 1024u);
    ASSERT_EQ(arena.used_bytes(), 0u);
    ASSERT_EQ(arena.remaining_bytes(), 1024u);

    // Allocate 128 bytes with 64-byte alignment
    void* ptr1 = arena.allocate(128, 64);
    ASSERT_NE(ptr1, nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr1) % 64, 0u);
    ASSERT_EQ(arena.used_bytes(), 128u);

    // Allocate array of 10 floats
    float* float_arr = arena.allocate_array<float>(10);
    ASSERT_NE(float_arr, nullptr);
    ASSERT_TRUE(arena.used_bytes() > 128u);

    // Attempt allocation exceeding capacity
    void* huge_alloc = arena.allocate(2048, 64);
    ASSERT_EQ(huge_alloc, nullptr); // Safe budget protection

    // Reset arena
    arena.reset();
    ASSERT_EQ(arena.used_bytes(), 0u);
    ASSERT_EQ(arena.remaining_bytes(), 1024u);
}
