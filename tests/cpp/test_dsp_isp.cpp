// tests/cpp/test_dsp_isp.cpp
#include "test_framework.hpp"
#include <stv/imaging/dsp_isp_engine.hpp>
#include <stv/imaging/fused_isp.hpp>
#include <stv/core/tensor.hpp>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <random>

using namespace stv::imaging;
using namespace stv::core;

STV_TEST(DSPISP, AnisotropicDiffusionSmoothNoise) {
    constexpr size_t width = 64;
    constexpr size_t height = 64;
    const size_t total_size = width * height;

    std::vector<float> img(total_size, 0.5f);
    // Add sharp vertical step edge down the middle: Left is 0.2f, Right is 0.8f
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = width / 2; x < width; ++x) {
            img[y * width + x] = 0.8f;
        }
        for (size_t x = 0; x < width / 2; ++x) {
            img[y * width + x] = 0.2f;
        }
    }

    // Add high-frequency Gaussian noise to homogenous regions
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    for (size_t i = 0; i < total_size; ++i) {
        img[i] += noise(rng);
    }

    // Compute variance in left homogeneous region before diffusion
    auto compute_left_var = [&](const std::vector<float>& buf) -> float {
        float mean = 0.0f;
        size_t count = 0;
        for (size_t y = 5; y < height - 5; ++y) {
            for (size_t x = 5; x < width / 2 - 5; ++x) {
                mean += buf[y * width + x];
                count++;
            }
        }
        mean /= count;
        float var = 0.0f;
        for (size_t y = 5; y < height - 5; ++y) {
            for (size_t x = 5; x < width / 2 - 5; ++x) {
                float diff = buf[y * width + x] - mean;
                var += diff * diff;
            }
        }
        return var / count;
    };

    float var_before = compute_left_var(img);

    std::vector<float> diffused(total_size);
    DifferentialISPEngine::anisotropic_diffusion_step(
        img.data(), diffused.data(), width, height, 0.08f, 0.15f, 3
    );

    float var_after = compute_left_var(diffused);

    // Variance in flat region must be reduced (noise smoothed)
    ASSERT_TRUE(var_after < var_before * 0.70f);

    // Contrast across the step edge must remain sharp: Left vs Right difference
    size_t mid_y = height / 2;
    float edge_left = diffused[mid_y * width + (width / 2 - 2)];
    float edge_right = diffused[mid_y * width + (width / 2 + 2)];
    float step_contrast = edge_right - edge_left;
    ASSERT_TRUE(step_contrast > 0.45f); // Preserved step edge despite diffusion!
}

STV_TEST(DSPISP, HomomorphicRetinexIlluminationInvariance) {
    constexpr size_t width = 32;
    constexpr size_t height = 32;
    const size_t total_size = width * height;

    std::vector<float> base_scene(total_size);
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            base_scene[y * width + x] = 0.3f + 0.4f * static_cast<float>((x * 3 + y * 7) % 17) / 17.0f;
        }
    }

    // Create Scene 1 (Normal lighting) and Scene 2 (Harsh lighting gradient: 3x illumination ramp)
    std::vector<float> scene_normal = base_scene;
    std::vector<float> scene_harsh(total_size);
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            float illum_scale = 0.5f + 2.5f * (static_cast<float>(x + y) / static_cast<float>(width + height));
            scene_harsh[y * width + x] = base_scene[y * width + x] * illum_scale;
        }
    }

    // Estimate illumination via separable Gaussian blur
    std::vector<float> illum1(total_size), illum2(total_size);
    DifferentialISPEngine::fast_separable_gaussian_blur(scene_normal.data(), illum1.data(), width, height, 4, 1.5f);
    DifferentialISPEngine::fast_separable_gaussian_blur(scene_harsh.data(), illum2.data(), width, height, 4, 1.5f);

    // Compute log-reflectance
    std::vector<float> refl1(total_size), refl2(total_size);
    DifferentialISPEngine::homomorphic_retinex_normalize(scene_normal.data(), illum1.data(), refl1.data(), total_size);
    DifferentialISPEngine::homomorphic_retinex_normalize(scene_harsh.data(), illum2.data(), refl2.data(), total_size);

    // Compute Cosine Similarity between refl1 and refl2
    double dot_prod = 0.0, norm1 = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < total_size; ++i) {
        dot_prod += refl1[i] * refl2[i];
        norm1 += refl1[i] * refl1[i];
        norm2 += refl2[i] * refl2[i];
    }
    double cosine_sim = dot_prod / (std::sqrt(norm1) * std::sqrt(norm2) + 1e-8);

    // Cosine similarity between normal and harsh lighting reflectance must be high (> 0.95)
    ASSERT_TRUE(cosine_sim > 0.95);
}

STV_TEST(DSPISP, FastSeparableBlurImpulseResponse) {
    constexpr size_t width = 21;
    constexpr size_t height = 21;
    const size_t total_size = width * height;

    std::vector<float> impulse(total_size, 0.0f);
    impulse[(height / 2) * width + (width / 2)] = 1.0f; // Center delta impulse

    std::vector<float> blurred(total_size, 0.0f);
    DifferentialISPEngine::fast_separable_gaussian_blur(impulse.data(), blurred.data(), width, height, 5, 2.0f);

    // Energy must sum to approximately 1.0 (mass conservation)
    float total_energy = 0.0f;
    for (float val : blurred) {
        total_energy += val;
    }
    ASSERT_NEAR(total_energy, 1.0f, 0.05f);

    // Peak must remain at the exact center
    float center_val = blurred[(height / 2) * width + (width / 2)];
    float neighbor_val = blurred[(height / 2) * width + (width / 2 + 1)];
    ASSERT_TRUE(center_val > neighbor_val);
}

STV_TEST(DSPISP, FusedISP2NativeRetinexMode) {
    constexpr int orig_w = 640;
    constexpr int orig_h = 480;
    constexpr int target_w = 320;
    constexpr int target_h = 320;

    std::vector<uint8_t> bgr(orig_w * orig_h * 3);
    for (size_t i = 0; i < bgr.size(); ++i) {
        bgr[i] = static_cast<uint8_t>((i * 7) % 256);
    }

    STVTensor tensor({1, 3, target_h, target_w}, DataType::kFloat32, MemoryLayout::kNCHW);
    float mean_rgb[3] = {0.0f, 0.0f, 0.0f};
    float std_rgb[3]  = {1.0f, 1.0f, 1.0f};

    ISPEnhanceOptions options;
    options.enable_retinex = true;
    options.retinex_weight = 0.35f;

    LetterboxMeta meta = process_fused_isp(
        bgr.data(), orig_w, orig_h, tensor, mean_rgb, std_rgb, 114, true, options
    );

    ASSERT_EQ(tensor.size(2), target_h);
    ASSERT_EQ(tensor.size(3), target_w);

    const float* data = tensor.data<float>();
    // Check that there are no NaNs or Infs anywhere in the tensor
    for (int64_t i = 0; i < tensor.numel(); ++i) {
        ASSERT_FALSE(std::isnan(data[i]));
        ASSERT_FALSE(std::isinf(data[i]));
    }

    // Verify padding region matches exact normalized pad value (114.0f / 255.0f)
    if (meta.pad_y > 2) {
        float pad_sample = data[(meta.pad_y - 2) * target_w + 100];
        ASSERT_NEAR(pad_sample, 114.0f / 255.0f, 1e-4f);
    }
}
