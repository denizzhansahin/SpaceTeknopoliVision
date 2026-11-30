// tests/cpp/test_mobile_vulkan.cpp
#include "test_framework.hpp"
#include "stv/core/tensor_pack.hpp"
#include "stv/hal/vulkan_adreno_opt.hpp"
#include "stv/hal/vulkan_mali_opt.hpp"
#include "stv/hal/vulkan_backend.hpp"
#include "stv/hal/gles32_backend.hpp"
#include "stv/runtime/stvm_crypto.hpp"
#include "stv/runtime/stvm_loader.hpp"
#include "stv/runtime/graph_executor.hpp"

#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>

using namespace stv;

STV_TEST(Mobile, TensorPackRoundTripF32) {
    const int64_t N = 2;
    const int64_t C = 7; // Non-multiple of 4 to test zero-padding
    const int64_t H = 8;
    const int64_t W = 8;
    const int64_t total_nchw = N * C * H * W;

    std::vector<float> src(total_nchw);
    for (int64_t i = 0; i < total_nchw; ++i) {
        src[i] = static_cast<float>(i * 0.1f + 0.05f);
    }

    const int64_t C4 = core::TensorPack::get_c4(C); // ceil(7/4) = 2
    ASSERT_EQ(C4, 2);

    std::vector<float> packed(N * C4 * H * W * 4);
    std::vector<float> unpacked(total_nchw);

    // 1. Pack NCHW -> NC4HW4
    auto status1 = core::TensorPack::nchw_to_nc4hw4_f32(src.data(), packed.data(), N, C, H, W);
    ASSERT_TRUE(status1.is_ok());

    // Verify padded channel 7 is zeroed
    // c4 = 1, k = 3 (index 7) should be 0.0f
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t hw = 0; hw < H * W; ++hw) {
            float pad_val = packed[((n * C4 + 1) * (H * W) + hw) * 4 + 3];
            ASSERT_EQ(pad_val, 0.0f);
        }
    }

    // 2. Unpack NC4HW4 -> NCHW
    auto status2 = core::TensorPack::nc4hw4_to_nchw_f32(packed.data(), unpacked.data(), N, C, H, W);
    ASSERT_TRUE(status2.is_ok());

    // 3. Bitwise exactness check
    for (int64_t i = 0; i < total_nchw; ++i) {
        ASSERT_EQ(src[i], unpacked[i]);
    }
}

STV_TEST(Mobile, TensorPackRoundTripFP16) {
    const int64_t N = 1;
    const int64_t C = 10;
    const int64_t H = 4;
    const int64_t W = 4;
    const int64_t total_nchw = N * C * H * W;

    std::vector<uint16_t> src(total_nchw);
    for (int64_t i = 0; i < total_nchw; ++i) {
        src[i] = static_cast<uint16_t>(i * 17 + 3);
    }

    const int64_t C4 = core::TensorPack::get_c4(C); // ceil(10/4) = 3
    std::vector<uint16_t> packed(N * C4 * H * W * 4);
    std::vector<uint16_t> unpacked(total_nchw);

    auto status1 = core::TensorPack::nchw_to_nc4hw4_fp16(src.data(), packed.data(), N, C, H, W);
    ASSERT_TRUE(status1.is_ok());

    auto status2 = core::TensorPack::nc4hw4_to_nchw_fp16(packed.data(), unpacked.data(), N, C, H, W);
    ASSERT_TRUE(status2.is_ok());

    for (int64_t i = 0; i < total_nchw; ++i) {
        ASSERT_EQ(src[i], unpacked[i]);
    }
}

STV_TEST(Mobile, NHWCToNC4HW4Direct) {
    const int64_t N = 1;
    const int64_t H = 16;
    const int64_t W = 16;
    const int64_t C = 3; // RGB Camera frame
    const int64_t total_nhwc = N * H * W * C;

    std::vector<float> nhwc(total_nhwc);
    for (int64_t i = 0; i < total_nhwc; ++i) {
        nhwc[i] = static_cast<float>(i % 256) / 255.0f;
    }

    const int64_t C4 = core::TensorPack::get_c4(C); // 1
    std::vector<float> nc4hw4(N * C4 * H * W * 4);
    std::vector<float> nhwc_restored(total_nhwc);

    auto s1 = core::TensorPack::nhwc_to_nc4hw4_f32(nhwc.data(), nc4hw4.data(), N, H, W, C);
    ASSERT_TRUE(s1.is_ok());

    auto s2 = core::TensorPack::nc4hw4_to_nhwc_f32(nc4hw4.data(), nhwc_restored.data(), N, C, H, W);
    ASSERT_TRUE(s2.is_ok());

    for (int64_t i = 0; i < total_nhwc; ++i) {
        ASSERT_NEAR(nhwc[i], nhwc_restored[i], 1e-6f);
    }
}

STV_TEST(Mobile, AdrenoTextureCacheOptimizer) {
    ASSERT_TRUE(hal::VulkanAdrenoOpt::is_adreno_device("Qualcomm Adreno (TM) 740"));
    ASSERT_TRUE(hal::VulkanAdrenoOpt::is_adreno_device("Adreno 660 GPU"));
    ASSERT_FALSE(hal::VulkanAdrenoOpt::is_adreno_device("ARM Mali-G710"));

    uint32_t lx, ly, gx, gy;
    hal::VulkanAdrenoOpt::compute_optimal_workgroup_tiles(640, 640, lx, ly, gx, gy);
    ASSERT_EQ(lx, 16);
    ASSERT_EQ(ly, 16);
    ASSERT_EQ(gx, 40);
    ASSERT_EQ(gy, 40);

    // Test Adreno L1 fused FMA execution
    const int64_t W = 8;
    const int64_t H = 8;
    const int64_t C4 = 2;
    std::vector<float> in_buf(C4 * H * W * 4, 2.0f);
    std::vector<float> out_buf(C4 * H * W * 4, 0.0f);

    auto status = hal::VulkanAdrenoOpt::execute_adreno_fused_fma(
        in_buf.data(), out_buf.data(), W, H, C4, /*alpha=*/1.5f, /*beta=*/0.5f
    );
    ASSERT_TRUE(status.is_ok());

    for (size_t i = 0; i < out_buf.size(); ++i) {
        ASSERT_NEAR(out_buf[i], 3.5f, 1e-5f);
    }
}

STV_TEST(Mobile, MaliSubgroupOptimizer) {
    ASSERT_TRUE(hal::VulkanMaliOpt::is_mali_device("ARM Mali-G715 Immortalis"));
    ASSERT_TRUE(hal::VulkanMaliOpt::is_mali_device("Mali-G77 MC9"));
    ASSERT_FALSE(hal::VulkanMaliOpt::is_mali_device("Apple M4 GPU"));

    // Subgroup size: 16
    const size_t num_vectors = 32; // 2 subgroups of 16
    std::vector<float> in_data(num_vectors * 4, 1.0f);
    std::vector<float> out_data(num_vectors * 4, 0.0f);

    auto status = hal::VulkanMaliOpt::execute_mali_subgroup_simulated(
        in_data.data(), out_data.data(), num_vectors * 4, /*scale=*/2.0f, /*bias=*/1.0f
    );
    ASSERT_TRUE(status.is_ok());

    // in each 16-wide subgroup: sum of 16 vectors of 1.0 = 16.0
    // expected = 1.0 * 2.0 + 1.0 + 16.0 * 0.01 = 3.16
    for (size_t i = 0; i < out_data.size(); ++i) {
        ASSERT_NEAR(out_data[i], 3.16f, 1e-5f);
    }
}

STV_TEST(Mobile, GLES32HeadlessExecution) {
    hal::GLES32Backend gles;
    auto s1 = gles.initialize_surfaceless_egl();
    ASSERT_TRUE(s1.is_ok());
    ASSERT_TRUE(gles.is_initialized());

    const int32_t W = 4;
    const int32_t H = 4;
    std::vector<float> in_px(W * H * 4, 3.0f);
    std::vector<float> out_px(W * H * 4, 0.0f);

    auto s2 = gles.dispatch_compute_conv2d(in_px.data(), out_px.data(), W, H, 2.0f, -1.0f);
    ASSERT_TRUE(s2.is_ok());

    for (size_t i = 0; i < out_px.size(); ++i) {
        ASSERT_NEAR(out_px[i], 5.0f, 1e-5f);
    }
}

STV_TEST(Mobile, AES256GCM_EncryptionDecryptionAndTamper) {
    std::array<uint8_t, 32> key;
    for (size_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(i * 3 + 7);

    std::array<uint8_t, 12> iv;
    for (size_t i = 0; i < 12; ++i) iv[i] = static_cast<uint8_t>(i * 5 + 1);

    const std::string secret_data = "SpaceTeknopoliVision Proprietary Neural Weights Data String 2026!";
    const size_t len = secret_data.size();

    std::vector<uint8_t> ciphertext;
    std::array<uint8_t, 16> tag;

    // 1. Encrypt
    auto s_enc = runtime::STVMCrypto::encrypt_gcm(
        reinterpret_cast<const uint8_t*>(secret_data.data()),
        len,
        key,
        iv,
        ciphertext,
        tag
    );
    ASSERT_TRUE(s_enc.is_ok());
    ASSERT_EQ(ciphertext.size(), len);

    // 2. Decrypt valid
    std::vector<uint8_t> decrypted;
    auto s_dec = runtime::STVMCrypto::decrypt_gcm(
        ciphertext.data(),
        ciphertext.size(),
        key,
        iv,
        tag,
        decrypted
    );
    ASSERT_TRUE(s_dec.is_ok());
    ASSERT_EQ(decrypted.size(), len);

    std::string dec_str(reinterpret_cast<const char*>(decrypted.data()), decrypted.size());
    ASSERT_EQ(secret_data, dec_str);

    // 3. Tamper detection: modify 1 byte in ciphertext
    ciphertext[0] ^= 0x01;
    std::vector<uint8_t> tampered_dec;
    auto s_tamper = runtime::STVMCrypto::decrypt_gcm(
        ciphertext.data(),
        ciphertext.size(),
        key,
        iv,
        tag,
        tampered_dec
    );
    ASSERT_FALSE(s_tamper.is_ok());
    ASSERT_EQ(tampered_dec.size(), 0);
}

STV_TEST(Mobile, EncryptedSTVMAndGraphExecutor) {
    const std::string test_path = "test_enc_model.stvm";
    const std::string meta = "{\"model_variant\":\"nano\",\"num_obj_classes\":3,\"num_segm_classes\":2,\"num_queries\":50}";
    const std::string graph = "[{\"name\":\"stem.weight\",\"shape\":[16,3,3,3],\"offset\":0,\"size_bytes\":64}]";

    std::array<uint8_t, 32> key;
    std::array<uint8_t, 12> iv;
    for (size_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(i + 1);
    for (size_t i = 0; i < 12; ++i) iv[i] = static_cast<uint8_t>(i + 10);

    std::vector<uint8_t> raw_weights(128, 0x5A);

    // 1. Write encrypted .stvm
    bool write_ok = runtime::STVMModelWriter::write_encrypted_stvm_file(
        test_path, meta, graph, raw_weights.data(), raw_weights.size(), key, iv
    );
    ASSERT_TRUE(write_ok);

    // 2. Load via STVMModelLoader
    runtime::STVMModelLoader loader;
    ASSERT_TRUE(loader.load_from_file_mmap(test_path));
    ASSERT_EQ(loader.header().is_encrypted, 1);

    std::vector<uint8_t> dec_weights;
    ASSERT_TRUE(loader.load_encrypted_weights(key, dec_weights));
    ASSERT_EQ(dec_weights.size(), raw_weights.size());
    ASSERT_EQ(dec_weights[0], 0x5A);

    // 3. Run GraphExecutor with encrypted model
    runtime::GraphExecutor executor;
    auto load_status = executor.load_model(test_path, key.data());
    ASSERT_TRUE(load_status.is_ok());
    ASSERT_EQ(executor.get_num_obj_classes(), 3);
    ASSERT_EQ(executor.get_num_queries(), 50);

    // Set backend to Vulkan
    executor.set_backend(hal::BackendType::kVulkan);

    std::vector<float> input_img(1 * 3 * 32 * 32, 0.5f);
    runtime::ExecutionResult result;
    auto fwd_status = executor.forward(input_img.data(), 1, 32, 32, 0.2f, result);
    ASSERT_TRUE(fwd_status.is_ok());
    ASSERT_TRUE(result.num_detections > 0);
    ASSERT_EQ(result.pred_boxes.size(), static_cast<size_t>(result.num_detections * 4));
}
