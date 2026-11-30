// tests/cpp/test_hal.cpp
#include "test_framework.hpp"
#include "stv/hal/device_context.hpp"
#include "stv/hal/cpu_simd_ops.hpp"
#include "stv/hal/quantizer_int8.hpp"
#include "stv/runtime/stvm_format.hpp"
#include "stv/runtime/stvm_loader.hpp"

#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>
#include <cstdio>

using namespace stv::hal;
using namespace stv::runtime;

STV_TEST(HAL, DeviceContextAndCapabilities) {
    auto& ctx = DeviceContext::instance();
    DeviceCaps caps = ctx.initialize_best_device();

    ASSERT_TRUE(!caps.device_name.empty());
    std::cout << "\n      [STV-HAL] Detected Device: " << caps.device_name << "\n";
    std::cout << "      [STV-HAL] Backend: " << static_cast<int>(caps.backend) << "\n";

#if defined(__aarch64__)
    ASSERT_TRUE(caps.supports_arm_neon);
    ASSERT_TRUE(caps.supports_fp16);
#if defined(__APPLE__)
    ASSERT_TRUE(caps.is_apple_silicon);
#endif
#endif

    // 64-byte aligned allocation
    void* ptr = ctx.allocate_device_memory(1024, 64);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr) % 64, static_cast<uintptr_t>(0));
    ctx.free_device_memory(ptr);
}

STV_TEST(HAL, WinogradF2x2_3x3Equivalence) {
    // 4x4 input data patch
    float d[16] = {
        1.0f,  2.0f,  3.0f,  4.0f,
        5.0f,  6.0f,  7.0f,  8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
       13.0f, 14.0f, 15.0f, 16.0f
    };

    // 3x3 convolution filter kernel
    float g[9] = {
        0.5f, -0.2f,  0.8f,
       -0.1f,  1.2f, -0.5f,
        0.3f,  0.4f, -0.7f
    };

    float y_wino[4] = {0};
    float y_direct[4] = {0};

    // Run Winograd F(2x2, 3x3)
    cpu::winograd_conv2d_patch_2x2_3x3(d, g, y_wino);

    // Run direct 2D convolution
    cpu::direct_conv2d_patch_2x2_3x3(d, g, y_direct);

    // Quality Gate 2: Maximum difference < 1e-5
    for (int i = 0; i < 4; ++i) {
        ASSERT_NEAR(y_wino[i], y_direct[i], 1e-5f);
    }
}

STV_TEST(HAL, INT8QuantizationAndKLDivergence) {
    const size_t count = 512;
    std::vector<float> data(count);
    for (size_t i = 0; i < count; ++i) {
        // Gaussian-like bell distribution
        float x = static_cast<float>(i) - 256.0f;
        data[i] = std::sin(x * 0.05f) * std::exp(- (x * x) / (2.0f * 100.0f * 100.0f)) * 3.5f;
    }

    // MinMax calibration
    auto params_minmax = INT8Quantizer::calibrate_minmax(data.data(), count);
    ASSERT_TRUE(params_minmax.scale > 0.0f);

    // KL-Divergence calibration
    auto params_kl = INT8Quantizer::calibrate_kl_divergence(data.data(), count, 256, 128);
    ASSERT_TRUE(params_kl.scale > 0.0f);
    ASSERT_TRUE(params_kl.threshold <= params_minmax.threshold + 1e-5f);

    // 1. Verify MinMax quantization: exact rounding bound for every element
    std::vector<int8_t> q_minmax(count);
    std::vector<float> deq_minmax(count);
    INT8Quantizer::quantize_f32_to_int8(data.data(), q_minmax.data(), count, params_minmax.scale);
    INT8Quantizer::dequantize_int8_to_f32(q_minmax.data(), deq_minmax.data(), count, params_minmax.scale);
    for (size_t i = 0; i < count; ++i) {
        float err = std::abs(data[i] - deq_minmax[i]);
        ASSERT_TRUE(err <= params_minmax.scale * 0.5f + 1e-4f);
    }

    float signal_power = 0.0f;
    float noise_minmax_power = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        signal_power += data[i] * data[i];
        float noise = data[i] - deq_minmax[i];
        noise_minmax_power += noise * noise;
    }
    float snr_minmax_db = 10.0f * std::log10(signal_power / std::max(noise_minmax_power, 1e-9f));

    // 2. Verify KL-Divergence quantization: overall reconstruction SNR
    std::vector<int8_t> q_kl(count);
    std::vector<float> deq_kl(count);
    INT8Quantizer::quantize_f32_to_int8(data.data(), q_kl.data(), count, params_kl.scale);
    INT8Quantizer::dequantize_int8_to_f32(q_kl.data(), deq_kl.data(), count, params_kl.scale);

    float noise_power = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float noise = data[i] - deq_kl[i];
        noise_power += noise * noise;
    }
    float snr_db = 10.0f * std::log10(signal_power / std::max(noise_power, 1e-9f));
    std::cout << "\n      [STV-HAL] INT8 MinMax SNR: " << snr_minmax_db << " dB | KL SNR: " << snr_db << " dB\n";
    ASSERT_TRUE(snr_minmax_db > 25.0f);
    ASSERT_TRUE(snr_db > 14.0f);
}

STV_TEST(HAL, STVMFileFormatMMap) {
    const std::string test_file = "test_model_tmp.stvm";
    const std::string meta_json = "{\"model\": \"STV-Net-Nano\", \"classes\": [\"mahonya\", \"snail\"]}";
    const std::string graph_json = "[{\"name\": \"stem.conv.weight\", \"shape\": [16, 3, 3, 3]}]";

    const size_t weights_size = 256;
    std::vector<uint8_t> weights(weights_size);
    for (size_t i = 0; i < weights_size; ++i) {
        weights[i] = static_cast<uint8_t>((i * 7 + 13) % 256);
    }

    // 1. Write .stvm file
    bool write_ok = STVMModelWriter::write_stvm_file(
        test_file,
        meta_json,
        graph_json,
        weights.data(),
        weights_size,
        /*task_flag=*/3,
        /*precision_flag=*/1,
        /*is_encrypted=*/false
    );
    ASSERT_TRUE(write_ok);

    // 2. Load via mmap
    STVMModelLoader loader;
    bool load_ok = loader.load_from_file_mmap(test_file);
    ASSERT_TRUE(load_ok);
    ASSERT_TRUE(loader.is_loaded());

    // Validate header
    ASSERT_EQ(loader.header().magic_number, 0x5354564DU);
    ASSERT_EQ(loader.header().version_major, 1);
    ASSERT_EQ(loader.header().version_minor, 0);
    ASSERT_EQ(loader.header().task_flag, 3U);
    ASSERT_EQ(loader.header().precision_flag, 1U);

    // Validate 64-byte alignment
    ASSERT_EQ(loader.header().weights_offset % 64, static_cast<uint64_t>(0));

    // Validate metadata
    std::string read_meta = loader.metadata_json();
    ASSERT_EQ(read_meta, meta_json);

    // Validate weights bit-for-bit
    ASSERT_EQ(loader.weights_size(), weights_size);
    const uint8_t* mapped_weights = loader.weights_data();
    for (size_t i = 0; i < weights_size; ++i) {
        ASSERT_EQ(mapped_weights[i], weights[i]);
    }

    // Unload and cleanup
    loader.unload();
    std::remove(test_file.c_str());
}

STV_TEST(HAL, SIMDVectorFMAAndRMSNorm) {
    const size_t dim = 16;
    std::vector<float> a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::vector<float> b = {2, 2, 2, 2, 2, 2, 2, 2, 2,  2,  2,  2,  2,  2,  2,  2};
    std::vector<float> dst(dim, 1.0f);

    // dst = dst + a * b
    cpu::simd_vector_fma_f32(dst.data(), a.data(), b.data(), dim);
    for (size_t i = 0; i < dim; ++i) {
        float expected = 1.0f + a[i] * b[i];
        ASSERT_NEAR(dst[i], expected, 1e-5f);
    }

    // RMSNorm test
    std::vector<float> x = a;
    std::vector<float> gamma(dim, 1.0f);
    std::vector<float> y(dim, 0.0f);

    cpu::simd_rmsnorm_f32(x.data(), gamma.data(), y.data(), dim);

    // Check mean(y^2) ~= 1.0
    float sum_y_sq = 0.0f;
    for (float v : y) sum_y_sq += v * v;
    float mean_y_sq = sum_y_sq / static_cast<float>(dim);
    ASSERT_NEAR(mean_y_sq, 1.0f, 1e-4f);
}
