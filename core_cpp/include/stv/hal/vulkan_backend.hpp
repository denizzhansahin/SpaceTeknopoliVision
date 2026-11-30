// core_cpp/include/stv/hal/vulkan_backend.hpp
#pragma once

#include <string>
#include <memory>
#include <vector>
#include "stv/core/status.hpp"
#include "stv/hal/device_context.hpp"
#include "stv/hal/vulkan_adreno_opt.hpp"
#include "stv/hal/vulkan_mali_opt.hpp"

namespace stv::hal {

/**
 * @brief Unified Vulkan 1.1/1.3 Compute Engine.
 * Dynamically queries GPU device properties and routes workload to either
 * Qualcomm Adreno (Texture Processor L1 Cache) or ARM Mali (16-wide Subgroup Engine).
 */
class VulkanBackend {
public:
    VulkanBackend();
    ~VulkanBackend();

    core::Status initialize(const std::string& preferred_device = "");
    void cleanup();

    bool is_initialized() const noexcept { return is_initialized_; }
    bool is_adreno() const noexcept { return is_adreno_; }
    bool is_mali() const noexcept { return is_mali_; }
    std::string get_device_name() const { return device_name_; }

    // Dispatches a mobile-optimized Conv2D layer in NC4HW4 format
    core::Status dispatch_conv2d_nc4hw4(
        const float* input,
        float* output,
        int64_t width,
        int64_t height,
        int64_t c4_blocks,
        float scale,
        float bias
    );

private:
    bool is_initialized_ = false;
    bool is_adreno_ = false;
    bool is_mali_ = false;
    std::string device_name_ = "Vulkan Generic Compute Device";
};

} // namespace stv::hal
