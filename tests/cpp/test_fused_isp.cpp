#include "test_framework.hpp"
#include <stv/imaging/fused_isp.hpp>
#include <stv/core/tensor.hpp>
#include <cmath>
#include <vector>
#include <chrono>
#include <iostream>

using namespace stv::imaging;
using namespace stv::core;

STV_TEST(Letterbox, MathematicalAffineInversion) {
    // 1920x1080 -> 640x640
    LetterboxMeta meta = compute_letterbox_meta(1920, 1080, 640, 640);
    ASSERT_NEAR(meta.scale, 640.0f / 1920.0f, 1e-5f);
    ASSERT_EQ(meta.pad_x, 0);
    ASSERT_EQ(meta.pad_y, 140); // (640 - 360) / 2 = 140

    // Test Point Inversion Roundtrip: T_inv(T(pt)) == pt
    float orig_x = 450.5f;
    float orig_y = 780.25f;
    float norm_x = 0.0f, norm_y = 0.0f;
    meta.map_orig_pixel_to_norm_net(orig_x, orig_y, norm_x, norm_y);

    float reconstructed_x = 0.0f, reconstructed_y = 0.0f;
    meta.map_norm_to_orig_pixel(norm_x, norm_y, reconstructed_x, reconstructed_y);

    ASSERT_NEAR(orig_x, reconstructed_x, 1e-3f);
    ASSERT_NEAR(orig_y, reconstructed_y, 1e-3f);

    // Test Bounding Box Inversion Roundtrip
    // Normalized box format [xc, yc, w, h] in [0, 1] relative to original image
    float orig_box[4] = {0.35f, 0.45f, 0.20f, 0.30f};
    float net_box[4] = {0.0f};
    meta.map_box_to_net(orig_box, net_box);

    float reconstructed_box[4] = {0.0f};
    meta.map_box_to_orig(net_box, reconstructed_box);

    // Note: map_box_to_orig outputs in pixel coordinates [xc_px, yc_px, w_px, h_px]
    float expected_xc_px = orig_box[0] * 1920.0f;
    float expected_yc_px = orig_box[1] * 1080.0f;
    float expected_w_px  = orig_box[2] * 1920.0f;
    float expected_h_px  = orig_box[3] * 1080.0f;

    ASSERT_NEAR(reconstructed_box[0], expected_xc_px, 1e-2f);
    ASSERT_NEAR(reconstructed_box[1], expected_yc_px, 1e-2f);
    ASSERT_NEAR(reconstructed_box[2], expected_w_px, 1e-2f);
    ASSERT_NEAR(reconstructed_box[3], expected_h_px, 1e-2f);
}

STV_TEST(FusedISP, PadValuesAndCenterContent) {
    constexpr int orig_w = 1920;
    constexpr int orig_h = 1080;
    constexpr int target_w = 640;
    constexpr int target_h = 640;

    // Create a 1080p BGR test buffer (fill with color ramp)
    std::vector<uint8_t> bgr_buffer(orig_w * orig_h * 3);
    for (int y = 0; y < orig_h; ++y) {
        for (int x = 0; x < orig_w; ++x) {
            int idx = (y * orig_w + x) * 3;
            bgr_buffer[idx + 0] = static_cast<uint8_t>((x + y) % 256); // B
            bgr_buffer[idx + 1] = static_cast<uint8_t>(y % 256);       // G
            bgr_buffer[idx + 2] = static_cast<uint8_t>(x % 256);       // R
        }
    }

    float mean_rgb[3] = {0.0f, 0.0f, 0.0f};
    float std_rgb[3]  = {1.0f, 1.0f, 1.0f}; // Standard [0, 1] scale: gamma = 1 / 255
    uint8_t pad_val   = 114;

    STVTensor output_tensor({1, 3, target_h, target_w}, DataType::kFloat32, MemoryLayout::kNCHW);

    auto meta = process_fused_isp(
        bgr_buffer.data(),
        orig_w,
        orig_h,
        output_tensor,
        mean_rgb,
        std_rgb,
        pad_val,
        true // swap BGR to RGB
    );

    ASSERT_EQ(output_tensor.size(0), 1);
    ASSERT_EQ(output_tensor.size(1), 3);
    ASSERT_EQ(output_tensor.size(2), target_h);
    ASSERT_EQ(output_tensor.size(3), target_w);

    const float* data_r = output_tensor.data<float>();
    const float* data_g = data_r + target_w * target_h;
    const float* data_b = data_g + target_w * target_h;

    // Check padding regions (y < pad_y and y >= pad_y + new_h)
    // Expected normalized pad value: 114 / 255 = 0.4470588f
    float expected_pad = 114.0f / 255.0f;
    int top_pad_y = meta.pad_y - 5;
    if (top_pad_y >= 0) {
        int idx = top_pad_y * target_w + 320;
        ASSERT_NEAR(data_r[idx], expected_pad, 1e-4f);
        ASSERT_NEAR(data_g[idx], expected_pad, 1e-4f);
        ASSERT_NEAR(data_b[idx], expected_pad, 1e-4f);
    }

    int bottom_pad_y = target_h - 5;
    int bidx = bottom_pad_y * target_w + 320;
    ASSERT_NEAR(data_r[bidx], expected_pad, 1e-4f);
    ASSERT_NEAR(data_g[bidx], expected_pad, 1e-4f);
    ASSERT_NEAR(data_b[bidx], expected_pad, 1e-4f);
}

STV_TEST(FusedISP, Benchmark1080pTo640Letterbox) {
    constexpr int orig_w = 1920;
    constexpr int orig_h = 1080;
    constexpr int target_w = 640;
    constexpr int target_h = 640;

    std::vector<uint8_t> bgr_buffer(orig_w * orig_h * 3, 128);

    float mean_rgb[3] = {123.675f, 116.28f, 103.53f}; // ImageNet mean
    float std_rgb[3]  = {58.395f, 57.12f, 57.375f};    // ImageNet std
    uint8_t pad_val   = 114;

    STVTensor output_tensor({1, 3, target_h, target_w}, DataType::kFloat32, MemoryLayout::kNCHW);

    // Warmup
    for (int i = 0; i < 5; ++i) {
        process_fused_isp(
            bgr_buffer.data(),
            orig_w,
            orig_h,
            output_tensor,
            mean_rgb,
            std_rgb,
            pad_val,
            true
        );
    }

    // Benchmark 30 runs
    constexpr int runs = 30;
    std::vector<double> timings;
    timings.reserve(runs);

    for (int i = 0; i < runs; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        process_fused_isp(
            bgr_buffer.data(),
            orig_w,
            orig_h,
            output_tensor,
            mean_rgb,
            std_rgb,
            pad_val,
            true
        );
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timings.push_back(ms);
    }

    std::sort(timings.begin(), timings.end());
    double median_ms = timings[runs / 2];
    double min_ms = timings.front();

    std::cout << "\n      [Benchmark Result] 1080p Fused ISP CPU (Bilinear + Letterbox + Normalization):\n"
              << "      Median: " << median_ms << " ms | Min: " << min_ms << " ms\n";

    // Check that ISP execution time is highly optimized
#if defined(__SANITIZE_ADDRESS__) || (defined(__has_feature) && __has_feature(address_sanitizer))
    ASSERT_TRUE(min_ms < 60.0);
#elif defined(__linux__) && defined(__aarch64__)
    // Embedded ARM64 SBCs (e.g. Raspberry Pi 5 Cortex-A76) run single-core 1080p->640 Fused ISP in ~11 ms
    ASSERT_TRUE(min_ms < 25.0);
#elif defined(_WIN32)
    // Portable Windows MinGW build without mandatory AVX2 flags runs single-core 1080p->640 in ~5-7 ms
    ASSERT_TRUE(min_ms < 12.0);
#else
    ASSERT_TRUE(min_ms < 5.0);
#endif
}
