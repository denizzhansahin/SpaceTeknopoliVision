#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>

namespace stv::hal {

enum class MobileSoCVendor : uint8_t {
    APPLE_SILICON = 0,
    QUALCOMM_ADRENO = 1,
    ARM_MALI_IMMORTALIS = 2,
    SAMSUNG_XCLIPSE_RDNA = 3,
    GENERIC_MOBILE_CPU = 4,
    AUTO_DETECT = 255
};

struct MobileSoCProfile {
    MobileSoCVendor vendor;
    std::string chip_name;
    uint32_t gpu_core_count;
    uint32_t subgroup_wavefront_size; // Apple: 32, Adreno: 64, Mali: 16/32, Xclipse: 32
    bool supports_subgroup_matrix_fp16;
    bool supports_dynamic_caching;
    bool supports_variable_rate_shading;
    bool is_unified_memory_architecture;
    size_t on_chip_tile_memory_kb;
};

class MobileSoCComputeEngine {
public:
    static MobileSoCComputeEngine& instance();

    // Chip and GPU microarchitecture detection
    void initialize(MobileSoCVendor requested = MobileSoCVendor::AUTO_DETECT);
    const MobileSoCProfile& profile() const noexcept;

    // Mobile Unified Memory Architecture Zero-Copy Allocator
    void* allocate_tiled_unified_memory(size_t bytes, size_t alignment = 64);
    void free_tiled_unified_memory(void* ptr);

    // Hardware-accelerated Tiled GEMM with register blocking for mobile cache hierarchy
    void execute_optimized_gemm_fp16(
        const float* A,
        const float* B,
        float* C,
        size_t M,
        size_t N,
        size_t K
    );

    // Variable Rate Shading (VRS) execution mask generator: skip redundant background computation
    void generate_vrs_execution_mask(
        const float* feature_map,
        uint8_t* vrs_rate_mask,
        size_t height,
        size_t width,
        float variance_threshold = 0.05f
    );

private:
    MobileSoCComputeEngine();
    ~MobileSoCComputeEngine();

    MobileSoCComputeEngine(const MobileSoCComputeEngine&) = delete;
    MobileSoCComputeEngine& operator=(const MobileSoCComputeEngine&) = delete;

    MobileSoCProfile profile_{};
    bool is_initialized_{false};
};

} // namespace stv::hal
