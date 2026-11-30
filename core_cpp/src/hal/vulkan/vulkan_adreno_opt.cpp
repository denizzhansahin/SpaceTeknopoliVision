// core_cpp/src/hal/vulkan/vulkan_adreno_opt.cpp
#include "stv/hal/vulkan_adreno_opt.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>

namespace stv::hal {

bool VulkanAdrenoOpt::is_adreno_device(const std::string& device_name) noexcept {
    std::string lower = device_name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lower.find("adreno") != std::string::npos;
}

void VulkanAdrenoOpt::compute_optimal_workgroup_tiles(
    uint32_t width,
    uint32_t height,
    uint32_t& local_x,
    uint32_t& local_y,
    uint32_t& num_groups_x,
    uint32_t& num_groups_y
) noexcept {
    // Adreno Texture Processor L1 cache lines are 64 bytes (8 texels of RGBA16F).
    // A 16x16 local workgroup (256 threads) matches the wave size of Adreno 6xx/7xx/8xx cores.
    local_x = 16;
    local_y = 16;
    num_groups_x = (width + local_x - 1) / local_x;
    num_groups_y = (height + local_y - 1) / local_y;
}

core::Status VulkanAdrenoOpt::execute_adreno_fused_fma(
    const float* in_nc4hw4,
    float* out_nc4hw4,
    int64_t width,
    int64_t height,
    int64_t c4_blocks,
    float alpha,
    float beta
) {
    if (!in_nc4hw4 || !out_nc4hw4) {
        return core::Status::InvalidArgument("Null pointer in execute_adreno_fused_fma");
    }

    const int64_t total_vectors = c4_blocks * height * width;
    for (int64_t idx = 0; idx < total_vectors; ++idx) {
        const float* in_vec = in_nc4hw4 + idx * 4;
        float* out_vec = out_nc4hw4 + idx * 4;

        out_vec[0] = in_vec[0] * alpha + beta;
        out_vec[1] = in_vec[1] * alpha + beta;
        out_vec[2] = in_vec[2] * alpha + beta;
        out_vec[3] = in_vec[3] * alpha + beta;
    }

    return core::Status::OK();
}

// Emulated FP16 conversion for testing without native half support
static inline float fp16_to_fp32(uint16_t h) noexcept {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp  = (h & 0x7C00) >> 10;
    uint32_t mant = (h & 0x03FF) << 13;

    if (exp == 0x1F) {
        exp = 0xFF;
    } else if (exp != 0) {
        exp += 127 - 15;
    }
    uint32_t f = sign | (exp << 23) | mant;
    float res;
    std::memcpy(&res, &f, sizeof(float));
    return res;
}

static inline uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(float));
    uint16_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x & 0x007FFFFF) >> 13;

    if (exp <= 0) {
        return sign;
    } else if (exp >= 31) {
        return sign | 0x7C00;
    }
    return sign | (exp << 10) | mant;
}

core::Status VulkanAdrenoOpt::execute_adreno_fused_fma_fp16(
    const uint16_t* in_nc4hw4,
    uint16_t* out_nc4hw4,
    int64_t width,
    int64_t height,
    int64_t c4_blocks,
    float alpha,
    float beta
) {
    if (!in_nc4hw4 || !out_nc4hw4) {
        return core::Status::InvalidArgument("Null pointer in execute_adreno_fused_fma_fp16");
    }

    const int64_t total_vectors = c4_blocks * height * width;
    for (int64_t idx = 0; idx < total_vectors; ++idx) {
        const uint16_t* in_vec = in_nc4hw4 + idx * 4;
        uint16_t* out_vec = out_nc4hw4 + idx * 4;

        for (int k = 0; k < 4; ++k) {
            float val = fp16_to_fp32(in_vec[k]);
            float res = val * alpha + beta;
            out_vec[k] = fp32_to_fp16(res);
        }
    }

    return core::Status::OK();
}

} // namespace stv::hal
