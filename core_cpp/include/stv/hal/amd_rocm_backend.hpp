#pragma once

#include "heterogeneous_engine.hpp"
#include <cstdlib>
#include <cstring>
#include <string>
#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(STV_ENABLE_ROCM)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#endif

namespace stv::hal {

class AMDROCmBackend : public HeterogeneousMemoryPool {
public:
    explicit AMDROCmBackend(int device_id = 0) {
#if defined(STV_ENABLE_ROCM)
        hipError_t err = hipSetDevice(device_id);
        if (err == hipSuccess) {
            hipDeviceProp_t props;
            hipGetDeviceProperties(&props, device_id);
            device_name_ = props.name;
            is_apu_ = props.integrated;
            hipblasCreate(&hipblas_handle_);
            is_active_ = true;
        } else {
            device_name_ = "AMD ROCm Fallback Emulation";
            is_active_ = false;
        }
#else
        (void)device_id;
        device_name_ = "AMD ROCm Portable Emulation (Host CPU SIMD)";
        is_active_ = false;
#endif
    }

    ~AMDROCmBackend() override {
#if defined(STV_ENABLE_ROCM)
        if (hipblas_handle_) {
            hipblasDestroy(hipblas_handle_);
        }
#endif
    }

    void* allocate_shared(size_t bytes) override {
#if defined(STV_ENABLE_ROCM)
        if (is_active_) {
            void* dev_ptr = nullptr;
            // Managed/Unified memory allocation for zero-copy APU or PCIe Unified Memory
            if (hipMallocManaged(&dev_ptr, bytes) == hipSuccess) {
                return dev_ptr;
            }
        }
#endif
        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(bytes, 64);
#else
        if (posix_memalign(&ptr, 64, bytes) != 0) {
            ptr = nullptr;
        }
#endif
        return ptr;
    }

    void free_shared(void* ptr) override {
        if (!ptr) return;
#if defined(STV_ENABLE_ROCM)
        if (is_active_) {
            hipFree(ptr);
            return;
        }
#endif
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    void synchronize() override {
#if defined(STV_ENABLE_ROCM)
        if (is_active_) {
            hipDeviceSynchronize();
        }
#endif
    }

    const std::string& device_name() const noexcept { return device_name_; }
    bool is_apu() const noexcept { return is_apu_; }

private:
    std::string device_name_;
    bool is_active_{false};
    bool is_apu_{false};
#if defined(STV_ENABLE_ROCM)
    hipblasHandle_t hipblas_handle_{nullptr};
#endif
};

} // namespace stv::hal
