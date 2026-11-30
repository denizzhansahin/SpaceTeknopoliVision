#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <iostream>

namespace stv::hal {

enum class HeterogeneousBackendType : uint8_t {
    CPU_SIMD = 0,
    INTEL_SYCL = 1,
    AMD_ROCM = 2,
    APPLE_METAL = 3,
    NVIDIA_CUDA = 4,
    AUTO_DISCOVER = 255
};

struct HeterogeneousDeviceCapabilities {
    HeterogeneousBackendType backend_type;
    std::string device_name;
    size_t total_memory_bytes;
    size_t available_memory_bytes;
    bool has_unified_memory;       // iGPU or Apple Unified Memory (Zero-Copy)
    bool supports_fp16_compute;
    bool supports_int8_compute;
    float peak_tflops_fp32;
};

class HeterogeneousMemoryPool {
public:
    virtual ~HeterogeneousMemoryPool() = default;
    virtual void* allocate_shared(size_t bytes) = 0;
    virtual void free_shared(void* ptr) = 0;
    virtual void synchronize() = 0;
};

class HeterogeneousComputeEngine {
public:
    static HeterogeneousComputeEngine& instance();

    // Backend initialization and capability querying
    void initialize(HeterogeneousBackendType requested = HeterogeneousBackendType::AUTO_DISCOVER);
    const HeterogeneousDeviceCapabilities& get_capabilities() const noexcept;
    HeterogeneousBackendType active_backend() const noexcept;

    // Zero-Copy Unified Shared Memory (USM) management
    void* allocate_zero_copy(size_t bytes);
    void free_zero_copy(void* ptr);

    // Asynchronous Pipelined Tensor Execution Engine
    void execute_parallel_pipeline(
        const float* input,
        float* output,
        size_t batch_size,
        size_t channels,
        size_t height,
        size_t width,
        float igpu_split_ratio = 0.65f
    );

    // Synchronization barrier
    void synchronize();

private:
    HeterogeneousComputeEngine();
    ~HeterogeneousComputeEngine();

    HeterogeneousComputeEngine(const HeterogeneousComputeEngine&) = delete;
    HeterogeneousComputeEngine& operator=(const HeterogeneousComputeEngine&) = delete;

    HeterogeneousBackendType active_backend_{HeterogeneousBackendType::CPU_SIMD};
    HeterogeneousDeviceCapabilities capabilities_{};
    std::unique_ptr<HeterogeneousMemoryPool> memory_pool_{nullptr};
    bool is_initialized_{false};
};

} // namespace stv::hal
