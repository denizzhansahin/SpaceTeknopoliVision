#include "stv/hal/mobile_soc_engine.hpp"
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace stv::hal {

MobileSoCComputeEngine::MobileSoCComputeEngine() = default;
MobileSoCComputeEngine::~MobileSoCComputeEngine() = default;

MobileSoCComputeEngine& MobileSoCComputeEngine::instance() {
    static MobileSoCComputeEngine s_inst;
    return s_inst;
}

void MobileSoCComputeEngine::initialize(MobileSoCVendor requested) {
    if (requested == MobileSoCVendor::AUTO_DETECT) {
#if defined(__APPLE__)
        requested = MobileSoCVendor::APPLE_SILICON;
#elif defined(__ANDROID__)
        requested = MobileSoCVendor::QUALCOMM_ADRENO;
#else
        requested = MobileSoCVendor::GENERIC_MOBILE_CPU;
#endif
    }

    profile_.vendor = requested;
    profile_.is_unified_memory_architecture = true;

    switch (requested) {
        case MobileSoCVendor::APPLE_SILICON:
            profile_.chip_name = "Apple Silicon GPU (A15-A18 / M1-M4 Metal 3)";
            profile_.gpu_core_count = 6;
            profile_.subgroup_wavefront_size = 32;
            profile_.supports_subgroup_matrix_fp16 = true;
            profile_.supports_dynamic_caching = true;
            profile_.supports_variable_rate_shading = true;
            profile_.on_chip_tile_memory_kb = 128;
            break;

        case MobileSoCVendor::QUALCOMM_ADRENO:
            profile_.chip_name = "Qualcomm Adreno 7xx/8xx (Neural Fusion / Matrix Cores)";
            profile_.gpu_core_count = 8;
            profile_.subgroup_wavefront_size = 64;
            profile_.supports_subgroup_matrix_fp16 = true;
            profile_.supports_dynamic_caching = false;
            profile_.supports_variable_rate_shading = true;
            profile_.on_chip_tile_memory_kb = 64;
            break;

        case MobileSoCVendor::ARM_MALI_IMMORTALIS:
            profile_.chip_name = "ARM Immortalis-G925 / Mali-G1 Ultra (TBDR Engine)";
            profile_.gpu_core_count = 12;
            profile_.subgroup_wavefront_size = 16;
            profile_.supports_subgroup_matrix_fp16 = true;
            profile_.supports_dynamic_caching = false;
            profile_.supports_variable_rate_shading = false;
            profile_.on_chip_tile_memory_kb = 32;
            break;

        case MobileSoCVendor::SAMSUNG_XCLIPSE_RDNA:
            profile_.chip_name = "Samsung Xclipse 940 (AMD RDNA 3 Mobile WGP)";
            profile_.gpu_core_count = 6;
            profile_.subgroup_wavefront_size = 32;
            profile_.supports_subgroup_matrix_fp16 = true;
            profile_.supports_dynamic_caching = false;
            profile_.supports_variable_rate_shading = true;
            profile_.on_chip_tile_memory_kb = 64;
            break;

        default:
            profile_.chip_name = "Generic ARM64 / Mobile Host CPU (NEON / SVE2)";
            profile_.gpu_core_count = 1;
            profile_.subgroup_wavefront_size = 4;
            profile_.supports_subgroup_matrix_fp16 = false;
            profile_.supports_dynamic_caching = false;
            profile_.supports_variable_rate_shading = false;
            profile_.on_chip_tile_memory_kb = 16;
            break;
    }
    is_initialized_ = true;
}

const MobileSoCProfile& MobileSoCComputeEngine::profile() const noexcept {
    return profile_;
}

void* MobileSoCComputeEngine::allocate_tiled_unified_memory(size_t bytes, size_t alignment) {
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(bytes, alignment);
#else
    if (posix_memalign(&ptr, alignment, bytes) != 0) ptr = nullptr;
#endif
    return ptr;
}

void MobileSoCComputeEngine::free_tiled_unified_memory(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void MobileSoCComputeEngine::execute_optimized_gemm_fp16(
    const float* A,
    const float* B,
    float* C,
    size_t M,
    size_t N,
    size_t K
) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return;

    // Tiled GEMM with register blocking for mobile cache hierarchy
    const size_t TILE = 8;
    for (size_t m0 = 0; m0 < M; m0 += TILE) {
        for (size_t n0 = 0; n0 < N; n0 += TILE) {
            size_t m_end = std::min(m0 + TILE, M);
            size_t n_end = std::min(n0 + TILE, N);

            for (size_t i = m0; i < m_end; ++i) {
                for (size_t j = n0; j < n_end; ++j) {
                    float sum = 0.0f;
                    for (size_t k = 0; k < K; ++k) {
                        sum += A[i * K + k] * B[k * N + j];
                    }
                    C[i * N + j] = sum;
                }
            }
        }
    }
}

void MobileSoCComputeEngine::generate_vrs_execution_mask(
    const float* feature_map,
    uint8_t* vrs_rate_mask,
    size_t height,
    size_t width,
    float variance_threshold
) {
    if (!feature_map || !vrs_rate_mask || height == 0 || width == 0) return;

    // 2x2 spatial tile level shading rate: 1 = full rate (1x1), 2 = half rate (2x2)
    for (size_t y = 0; y < height; y += 2) {
        for (size_t x = 0; x < width; x += 2) {
            float mean = 0.0f;
            size_t count = 0;
            for (size_t dy = 0; dy < 2 && (y + dy) < height; ++dy) {
                for (size_t dx = 0; dx < 2 && (x + dx) < width; ++dx) {
                    mean += feature_map[(y + dy) * width + (x + dx)];
                    count++;
                }
            }
            mean /= static_cast<float>(count);

            float var = 0.0f;
            for (size_t dy = 0; dy < 2 && (y + dy) < height; ++dy) {
                for (size_t dx = 0; dx < 2 && (x + dx) < width; ++dx) {
                    float diff = feature_map[(y + dy) * width + (x + dx)] - mean;
                    var += diff * diff;
                }
            }
            var /= static_cast<float>(count);

            uint8_t rate = (var < variance_threshold) ? 2 : 1;
            for (size_t dy = 0; dy < 2 && (y + dy) < height; ++dy) {
                for (size_t dx = 0; dx < 2 && (x + dx) < width; ++dx) {
                    vrs_rate_mask[(y + dy) * width + (x + dx)] = rate;
                }
            }
        }
    }
}

} // namespace stv::hal
