#pragma once

#include "heterogeneous_engine.hpp"
#include <cstdlib>
#include <cstring>
#include <string>
#include <memory>
#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(STV_ENABLE_SYCL)
#include <CL/sycl.hpp>
#endif

namespace stv::hal {

class IntelSYCLBackend : public HeterogeneousMemoryPool {
public:
    explicit IntelSYCLBackend(bool prefer_igpu = true) {
#if defined(STV_ENABLE_SYCL)
        try {
            sycl::device dev = prefer_igpu ? sycl::device(sycl::gpu_selector_v) : sycl::device(sycl::cpu_selector_v);
            queue_ = std::make_unique<sycl::queue>(dev, sycl::property::queue::in_order{});
            device_name_ = queue_->get_device().get_info<sycl::info::device::name>();
            is_igpu_ = queue_->get_device().is_gpu() && queue_->get_device().get_info<sycl::info::device::host_unified_memory>();
        } catch (const sycl::exception& e) {
            queue_ = std::make_unique<sycl::queue>(sycl::cpu_selector_v);
            device_name_ = "Intel SYCL Fallback CPU";
            is_igpu_ = false;
        }
#else
        (void)prefer_igpu;
        device_name_ = "Intel SYCL Portable Emulation (Host CPU SIMD)";
        is_igpu_ = false;
#endif
    }

    ~IntelSYCLBackend() override = default;

    void* allocate_shared(size_t bytes) override {
#if defined(STV_ENABLE_SYCL)
        if (queue_) {
            return sycl::malloc_shared(bytes, *queue_);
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
#if defined(STV_ENABLE_SYCL)
        if (queue_) {
            sycl::free(ptr, *queue_);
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
#if defined(STV_ENABLE_SYCL)
        if (queue_) {
            queue_->wait();
        }
#endif
    }

    const std::string& device_name() const noexcept { return device_name_; }
    bool is_igpu() const noexcept { return is_igpu_; }

private:
#if defined(STV_ENABLE_SYCL)
    std::unique_ptr<sycl::queue> queue_{nullptr};
#endif
    std::string device_name_;
    bool is_igpu_{false};
};

} // namespace stv::hal
