#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <algorithm>

namespace stv::runtime {

/**
 * @brief Public small scheduler & resource contracts conforming to Master Plan Section 5.1 & 5.2.
 */
struct ResourceBudget {
    uint32_t cpu_threads{1};
    uint32_t data_workers{0};
    uint32_t preprocess_workers{0};
    uint32_t io_workers{0};
    std::string gpu_device{"cpu"};
    size_t gpu_memory_budget_mb{0};
    float gpu_memory_fraction{0.0f};
    uint32_t concurrency{1};
    uint32_t queue_depth{3};
    bool multi_device_enabled{false};
    std::vector<std::string> devices;

    /**
     * @brief Computes worst-case queue buffer memory consumption in bytes:
     * M_frames = N_queued * H * W * C * b (Section 5.3).
     */
    static size_t calculate_queue_memory(uint32_t depth, uint32_t h, uint32_t w, uint32_t c, uint32_t bytes_per_elem = 1) {
        return static_cast<size_t>(depth) * static_cast<size_t>(h) * static_cast<size_t>(w) * static_cast<size_t>(c) * static_cast<size_t>(bytes_per_elem);
    }

    /**
     * @brief Computes maximum allowed CPU thread quota: N_req <= N_cpu * r_cpu.
     */
    static uint32_t clamp_cpu_threads(uint32_t requested, uint32_t logical_cpu, float max_ratio = 1.0f) {
        if (logical_cpu == 0) logical_cpu = 1;
        float r = std::clamp(max_ratio, 0.05f, 1.0f);
        uint32_t max_allowed = std::max(1u, static_cast<uint32_t>(static_cast<float>(logical_cpu) * r));
        return std::min(requested == 0 ? 1u : requested, max_allowed);
    }
};

} // namespace stv::runtime
