// core_cpp/src/hal/device_context.cpp
#include "stv/hal/device_context.hpp"

#include <iostream>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <cpuid.h>
    #endif
#elif defined(__aarch64__)
    #if defined(__APPLE__)
        #include <sys/types.h>
        #include <sys/sysctl.h>
    #elif defined(__linux__)
        #include <sys/auxv.h>
        #include <asm/hwcap.h>
    #endif
#endif

namespace stv::hal {

DeviceCaps DeviceContext::initialize_best_device() {
    if (initialized_) {
        return caps_;
    }

    detect_cpu_capabilities();

    // 1. Check NVIDIA CUDA
#if defined(STV_ENABLE_CUDA)
    if (detect_cuda_capabilities()) {
        initialized_ = true;
        return caps_;
    }
#endif

    // 2. Check Apple Silicon Metal / MLX
#if defined(__APPLE__)
    if (detect_apple_metal_capabilities()) {
        initialized_ = true;
        return caps_;
    }
#endif

    // 3. Check Vulkan Compute
#if defined(STV_ENABLE_VULKAN)
    if (detect_vulkan_capabilities()) {
        initialized_ = true;
        return caps_;
    }
#endif

    // 4. Default to Host CPU SIMD
    caps_.backend = BackendType::kCPU;
    caps_.device_name = "Host CPU SIMD Engine";
    initialized_ = true;
    return caps_;
}

void DeviceContext::set_backend_override(BackendType backend) noexcept {
    caps_.backend = backend;
}

void DeviceContext::detect_cpu_capabilities() {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax, ebx, ecx, edx;
    #if defined(_MSC_VER)
        int cpu_info[4];
        __cpuid(cpu_info, 7);
        ebx = cpu_info[1];
        ecx = cpu_info[2];
    #else
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
    #endif

    caps_.supports_avx2 = (ebx & (1 << 5)) != 0;
    caps_.supports_avx512 = (ebx & (1 << 16)) != 0;
    caps_.supports_avx512_vnni = (ecx & (1 << 11)) != 0;
    caps_.supports_fp16 = caps_.supports_avx512;
    caps_.supports_bf16 = caps_.supports_avx512_vnni;
#elif defined(__aarch64__)
    caps_.supports_arm_neon = true; // All ARM64 cores support NEON
    caps_.supports_fp16 = true;     // Standard on ARMv8.2-A+ (including Apple Silicon)
    caps_.supports_bf16 = true;

    #if defined(__APPLE__)
        caps_.is_apple_silicon = true;
        char buffer[128] = {0};
        size_t buffer_len = sizeof(buffer);
        if (sysctlbyname("machdep.cpu.brand_string", &buffer, &buffer_len, nullptr, 0) == 0) {
            caps_.device_name = std::string(buffer);
        } else {
            caps_.device_name = "Apple Silicon SoC";
        }
    #elif defined(__linux__)
        unsigned long hwcap = getauxval(AT_HWCAP);
        (void)hwcap;
        #if defined(HWCAP2_SVE2)
            unsigned long hwcap2 = getauxval(AT_HWCAP2);
            caps_.supports_arm_sve2 = (hwcap2 & HWCAP2_SVE2) != 0;
        #endif
    #endif
#endif
    caps_.supports_int8 = true;
}

bool DeviceContext::detect_cuda_capabilities() {
#if defined(STV_ENABLE_CUDA)
    caps_.backend = BackendType::kCUDA;
    caps_.device_name = "NVIDIA CUDA Acceleration Engine";
    caps_.supports_fp16 = true;
    caps_.supports_bf16 = true;
    caps_.supports_int8 = true;
    caps_.supports_cuda_graphs = true;
    return true;
#else
    return false;
#endif
}

bool DeviceContext::detect_apple_metal_capabilities() {
#if defined(__APPLE__)
    caps_.backend = BackendType::kAppleMLX;
    if (caps_.device_name.empty() || caps_.device_name == "Host CPU") {
        caps_.device_name = "Apple Silicon Metal 3 Unified Memory GPU";
    }
    caps_.is_apple_silicon = true;
    caps_.supports_fp16 = true;
    caps_.supports_bf16 = true;
    caps_.supports_int8 = true;
    return true;
#else
    return false;
#endif
}

bool DeviceContext::detect_vulkan_capabilities() {
#if defined(STV_ENABLE_VULKAN)
    caps_.backend = BackendType::kVulkan;
    caps_.device_name = "Vulkan 1.3 Compute Device";
    caps_.supports_fp16 = true;
    caps_.supports_int8 = true;
    caps_.supports_subgroups = true;
    caps_.subgroup_size = 16;
    return true;
#else
    return false;
#endif
}

void* DeviceContext::allocate_device_memory(size_t size_bytes, size_t alignment) {
    if (size_bytes == 0) return nullptr;
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(size_bytes, alignment);
#else
    if (posix_memalign(&ptr, alignment, size_bytes) != 0) {
        ptr = nullptr;
    }
#endif
    return ptr;
}

void DeviceContext::free_device_memory(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

} // namespace stv::hal
