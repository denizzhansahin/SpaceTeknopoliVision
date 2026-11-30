// core_cpp/include/stv/hal/vulkan_mali_opt.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include "stv/core/status.hpp"

namespace stv::hal {

/**
 * @brief ARM Mali (Bifrost / Valhall / Immortalis) Vulkan Subgroup Accelerator.
 * Mali GPU architectures excel at wide arithmetic ALUs and 16-wide Subgroup operations.
 * By utilizing f16vec4 SSBOs with subgroupBroadcast and subgroupAdd, register-level exchange
 * bypasses local memory latency.
 */
class VulkanMaliOpt {
public:
    VulkanMaliOpt() = default;
    ~VulkanMaliOpt() = default;

    // Checks if hardware device name contains "Mali"
    static bool is_mali_device(const std::string& device_name) noexcept;

    // Returns hardware subgroup size (typically 16 for Mali Bifrost/Valhall)
    static uint32_t get_optimal_subgroup_size() noexcept { return 16; }

    // Simulates the exact SPIR-V subgroup execution kernel (conv2d_ssbo_mali.comp)
    // for mathematical verification across any host CPU.
    static core::Status execute_mali_subgroup_simulated(
        const float* in_data,
        float* out_data,
        size_t total_elements,
        float scale,
        float bias
    );
};

} // namespace stv::hal
