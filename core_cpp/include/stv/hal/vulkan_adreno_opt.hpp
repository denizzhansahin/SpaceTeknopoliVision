// core_cpp/include/stv/hal/vulkan_adreno_opt.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include "stv/core/status.hpp"

namespace stv::hal {

/**
 * @brief Qualcomm Adreno L1 Texture Cache (Texture Processor) Accelerator.
 * On Adreno GPUs, allocating feature maps as VkImage (RGBA16F) and sampling with
 * sampler2D/texelFetch bypasses the slow SSBO path and routes memory through the L1 TP cache.
 */
class VulkanAdrenoOpt {
public:
    struct TextureDesc {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t channels_c4 = 0; // Number of RGBA/4-channel packs
        uint32_t bytes_per_pixel = 8; // 4 * sizeof(fp16)
    };

    VulkanAdrenoOpt() = default;
    ~VulkanAdrenoOpt() = default;

    // Checks if the hardware context identifies as a Qualcomm Adreno GPU
    static bool is_adreno_device(const std::string& device_name) noexcept;

    // Calculates optimal 2D workgroup tile dimensions for Adreno GMEM (General Memory)
    static void compute_optimal_workgroup_tiles(
        uint32_t width,
        uint32_t height,
        uint32_t& local_x,
        uint32_t& local_y,
        uint32_t& num_groups_x,
        uint32_t& num_groups_y
    ) noexcept;

    // Mathematical reference implementation for Adreno Texture Processor L1 fetch & FMA
    // Evaluates conv2d_nhwc4_adreno.comp logic with 100% bitwise fidelity
    static core::Status execute_adreno_fused_fma(
        const float* in_nc4hw4,
        float* out_nc4hw4,
        int64_t width,
        int64_t height,
        int64_t c4_blocks,
        float alpha,
        float beta
    );

    // FP16 version
    static core::Status execute_adreno_fused_fma_fp16(
        const uint16_t* in_nc4hw4,
        uint16_t* out_nc4hw4,
        int64_t width,
        int64_t height,
        int64_t c4_blocks,
        float alpha,
        float beta
    );
};

} // namespace stv::hal
