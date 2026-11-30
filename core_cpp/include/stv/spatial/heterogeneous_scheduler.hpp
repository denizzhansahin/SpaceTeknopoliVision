#pragma once

#include <cstdint>
#include <cstddef>
#include <array>
#include <algorithm>
#include <string_view>

namespace stv::spatial {

/**
 * @brief Stage priority levels conforming to Master Plan Section 21 & Section 30.
 * P0: Critical Pose & SLAM tracking (Guaranteed SLA, never stall).
 * P1: High priority Occupancy/Obstacle mapping.
 * P2: Medium priority Preview & rendering (frames can be dropped on overload).
 * P3: Low priority async Vector indexing & dense TSDF reconstruction (keyframe based).
 */
enum class StagePriorityCpp : uint8_t {
    CRITICAL_P0 = 0,
    HIGH_P1 = 1,
    MEDIUM_P2 = 2,
    LOW_ASYNC_P3 = 3
};

/**
 * @brief Dynamic QoS overload state machine.
 */
enum class PipelineOverloadStateCpp : uint8_t {
    NOMINAL = 0,     // Full resolution, full FPS, all stages active
    THROTTLED = 1,   // Reduce preview FPS, throttle async indexing
    DEGRADED = 2,    // Downsample perception resolution, increase keyframe spacing
    CRITICAL = 3     // Only P0 Pose and P1 Safety Map run; drop preview & async tasks
};

/**
 * @brief Execution backends for heterogeneous task mapping.
 */
enum class ExecutionBackendCpp : uint8_t {
    CPU_SIMD = 0,
    APPLE_METAL = 1,
    NVIDIA_CUDA = 2,
    FALLBACK_CPU = 3
};

/**
 * @brief Zero-heap stage telemetry record.
 */
struct StageExecutionTelemetryCpp {
    uint32_t stage_id{0};
    StagePriorityCpp priority{StagePriorityCpp::CRITICAL_P0};
    ExecutionBackendCpp backend{ExecutionBackendCpp::CPU_SIMD};
    uint64_t latency_ns{0};
    uint64_t queue_wait_ns{0};
    uint64_t transfer_ns{0};
    uint64_t memory_bytes{0};
    bool dropped{false};
    bool fallback_active{false};
};

/**
 * @brief Memory budget profile with tiered retention (Master Plan Section 30.3).
 */
struct MemoryBudgetProfileCpp {
    uint64_t max_ram_bytes{1024ULL * 1024ULL * 512ULL};       // 512 MB default limit
    uint64_t pinned_keyframe_bytes{1024ULL * 1024ULL * 128ULL}; // 128 MB reserved for pinned keyframes
    uint64_t active_map_bytes{1024ULL * 1024ULL * 192ULL};      // 192 MB for local occupancy/voxel
    uint64_t current_ram_usage_bytes{0};
    uint32_t pinned_keyframe_count{0};
    uint32_t total_blocks_allocated{0};
};

/**
 * @brief Utility-ranked memory block metadata for zero-heap cache eviction.
 */
struct MemoryBlockDescriptorCpp {
    uint32_t block_id{0};
    uint64_t size_bytes{0};
    float utility_score{1.0f};  // Higher = more informative / critical
    bool is_pinned{false};      // If true, cannot be evicted by memory manager
    bool is_active{false};
};

/**
 * @brief High-performance C++20 Zero-Heap Heterogeneous Scheduler.
 * Controls stage priority dispatching, queue backpressure, QoS graceful degradation,
 * cost-based backend mapping J(o,b), and tiered memory eviction.
 */
class HeterogeneousSchedulerCpp {
public:
    static constexpr size_t TELEMETRY_CAPACITY = 256;
    static constexpr size_t MEMORY_BLOCK_CAPACITY = 128;
    static constexpr size_t MAX_QUEUE_DEPTH = 16;

    explicit HeterogeneousSchedulerCpp(MemoryBudgetProfileCpp budget = MemoryBudgetProfileCpp{}) noexcept;

    // --- Dynamic QoS & Overload Management ---
    [[nodiscard]] PipelineOverloadStateCpp evaluate_overload_state(uint64_t current_frame_latency_ns) noexcept;
    [[nodiscard]] PipelineOverloadStateCpp current_overload_state() const noexcept;
    void force_overload_state(PipelineOverloadStateCpp state) noexcept;

    // --- Task Admission & Drop Policy ---
    [[nodiscard]] bool should_drop_or_throttle(StagePriorityCpp priority, size_t current_queue_len) const noexcept;

    // --- Heterogeneous Cost Function J(o,b) ---
    /**
     * @brief Computes J(o,b) = lambda_L * L + lambda_M * M + lambda_T * T.
     * Evaluates whether transferring to accelerator yields net latency advantage.
     */
    [[nodiscard]] float compute_backend_cost(
        uint32_t stage_id,
        ExecutionBackendCpp backend,
        uint64_t input_bytes,
        float nominal_cpu_ms,
        float nominal_accel_ms
    ) const noexcept;

    // --- Tiered Memory Management ---
    [[nodiscard]] bool allocate_block(uint32_t block_id, uint64_t size_bytes, float utility_score, bool pin = false) noexcept;
    bool pin_block(uint32_t block_id) noexcept;
    bool unpin_block(uint32_t block_id) noexcept;
    [[nodiscard]] uint32_t evict_lowest_utility_block() noexcept;

    [[nodiscard]] const MemoryBudgetProfileCpp& memory_budget() const noexcept { return budget_; }

    // --- Zero-Heap Telemetry Recording ---
    void record_stage_telemetry(const StageExecutionTelemetryCpp& telem) noexcept;
    [[nodiscard]] size_t telemetry_count() const noexcept { return telemetry_count_; }
    [[nodiscard]] const StageExecutionTelemetryCpp& get_telemetry(size_t index) const noexcept;

    void reset() noexcept;

private:
    MemoryBudgetProfileCpp budget_;
    PipelineOverloadStateCpp overload_state_{PipelineOverloadStateCpp::NOMINAL};

    std::array<StageExecutionTelemetryCpp, TELEMETRY_CAPACITY> telemetry_buffer_{};
    size_t telemetry_head_{0};
    size_t telemetry_count_{0};

    std::array<MemoryBlockDescriptorCpp, MEMORY_BLOCK_CAPACITY> memory_blocks_{};
    size_t memory_block_count_{0};

    uint64_t nominal_latency_threshold_ns_{33'333'333}; // 30 FPS target (33.3 ms)
    uint64_t throttled_threshold_ns_{50'000'000};       // 20 FPS threshold (50 ms)
    uint64_t degraded_threshold_ns_{80'000'000};        // 12.5 FPS threshold (80 ms)
};

} // namespace stv::spatial
