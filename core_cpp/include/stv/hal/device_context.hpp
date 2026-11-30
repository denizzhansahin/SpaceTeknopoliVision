// core_cpp/include/stv/hal/device_context.hpp
#pragma once

#include <string>
#include <memory>
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::hal {

enum class BackendType : uint8_t {
    kCPU = 0,
    kCUDA,
    kAppleMLX,
    kVulkan,
    kOpenGLES32
};

enum class MemoryLayout : uint8_t {
    kNCHW = 0,
    kNHWC,
    kNC4HW4,
    kNCHW16c
};

enum class PrecisionMode : uint8_t {
    kFP32 = 0,
    kFP16,
    kBF16,
    kINT8
};

struct DeviceCaps {
    BackendType backend = BackendType::kCPU;
    std::string device_name = "Host CPU";
    size_t total_memory_bytes = 0;
    size_t free_memory_bytes = 0;

    bool supports_fp16 = false;
    bool supports_bf16 = false;
    bool supports_int8 = true;

    // GPU Architecture Specifics
    bool is_apple_silicon = false;
    bool is_adreno_gpu = false;
    bool is_mali_gpu = false;
    bool supports_cuda_graphs = false;
    bool supports_subgroups = false;
    uint32_t subgroup_size = 0;

    // CPU SIMD Specifics
    bool supports_avx2 = false;
    bool supports_avx512 = false;
    bool supports_avx512_vnni = false;
    bool supports_arm_neon = false;
    bool supports_arm_sve2 = false;
};

class DeviceContext {
public:
    static DeviceContext& instance() {
        static DeviceContext ctx;
        return ctx;
    }

    DeviceCaps initialize_best_device();
    void set_backend_override(BackendType backend) noexcept;

    const DeviceCaps& caps() const noexcept { return caps_; }
    BackendType active_backend() const noexcept { return caps_.backend; }
    const std::string& get_device_name() const noexcept { return caps_.device_name; }

    void* allocate_device_memory(size_t size_bytes, size_t alignment = 64);
    void free_device_memory(void* ptr);

private:
    DeviceContext() = default;
    ~DeviceContext() = default;

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;

    void detect_cpu_capabilities();
    bool detect_cuda_capabilities();
    bool detect_vulkan_capabilities();
    bool detect_apple_metal_capabilities();

    DeviceCaps caps_;
    bool initialized_ = false;
};

} // namespace stv::hal
