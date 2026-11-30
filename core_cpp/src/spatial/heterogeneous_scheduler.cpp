#include "stv/spatial/heterogeneous_scheduler.hpp"

namespace stv::spatial {

HeterogeneousSchedulerCpp::HeterogeneousSchedulerCpp(MemoryBudgetProfileCpp budget) noexcept
    : budget_(budget) {
    telemetry_buffer_.fill(StageExecutionTelemetryCpp{});
    memory_blocks_.fill(MemoryBlockDescriptorCpp{});
}

PipelineOverloadStateCpp HeterogeneousSchedulerCpp::evaluate_overload_state(uint64_t current_frame_latency_ns) noexcept {
    if (current_frame_latency_ns > degraded_threshold_ns_) {
        overload_state_ = PipelineOverloadStateCpp::CRITICAL;
    } else if (current_frame_latency_ns > throttled_threshold_ns_) {
        overload_state_ = PipelineOverloadStateCpp::DEGRADED;
    } else if (current_frame_latency_ns > nominal_latency_threshold_ns_) {
        overload_state_ = PipelineOverloadStateCpp::THROTTLED;
    } else {
        overload_state_ = PipelineOverloadStateCpp::NOMINAL;
    }
    return overload_state_;
}

PipelineOverloadStateCpp HeterogeneousSchedulerCpp::current_overload_state() const noexcept {
    return overload_state_;
}

void HeterogeneousSchedulerCpp::force_overload_state(PipelineOverloadStateCpp state) noexcept {
    overload_state_ = state;
}

bool HeterogeneousSchedulerCpp::should_drop_or_throttle(StagePriorityCpp priority, size_t current_queue_len) const noexcept {
    // 1. Invariant: P0 Critical Pose & Tracking is NEVER dropped
    if (priority == StagePriorityCpp::CRITICAL_P0) {
        return false;
    }

    // 2. Queue bound enforcement: if queue exceeds maximum depth, drop lower priority tasks
    if (current_queue_len >= MAX_QUEUE_DEPTH) {
        return true;
    }

    // 3. Graceful degradation state checks
    switch (overload_state_) {
        case PipelineOverloadStateCpp::NOMINAL:
            return false;

        case PipelineOverloadStateCpp::THROTTLED:
            // Throttle async indexing if queue is filling up
            if (priority == StagePriorityCpp::LOW_ASYNC_P3 && current_queue_len > (MAX_QUEUE_DEPTH / 2)) {
                return true;
            }
            return false;

        case PipelineOverloadStateCpp::DEGRADED:
            // Drop async indexing entirely; throttle preview if queue is moderately full
            if (priority == StagePriorityCpp::LOW_ASYNC_P3) {
                return true;
            }
            if (priority == StagePriorityCpp::MEDIUM_P2 && current_queue_len > 4) {
                return true;
            }
            return false;

        case PipelineOverloadStateCpp::CRITICAL:
            // Only P0 and P1 are permitted; drop all P2 (preview) and P3 (async)
            if (priority == StagePriorityCpp::MEDIUM_P2 || priority == StagePriorityCpp::LOW_ASYNC_P3) {
                return true;
            }
            return false;
    }

    return false;
}

float HeterogeneousSchedulerCpp::compute_backend_cost(
    uint32_t stage_id,
    ExecutionBackendCpp backend,
    uint64_t input_bytes,
    float nominal_cpu_ms,
    float nominal_accel_ms
) const noexcept {
    (void)stage_id;
    // Host to device transfer model: assume ~10 GB/s PCIe/interconnect bandwidth
    // Transfer latency = (bytes / 10^10) * 1000 ms
    const float transfer_cost_ms = (static_cast<float>(input_bytes) / 10000000.0f);

    constexpr float LAMBDA_L = 1.0f; // Latency weight
    constexpr float LAMBDA_T = 1.2f; // Transfer penalty weight

    if (backend == ExecutionBackendCpp::CPU_SIMD || backend == ExecutionBackendCpp::FALLBACK_CPU) {
        // Zero transfer overhead for CPU
        return LAMBDA_L * nominal_cpu_ms;
    }

    // Accelerator: execution latency + transfer cost
    return (LAMBDA_L * nominal_accel_ms) + (LAMBDA_T * transfer_cost_ms);
}

bool HeterogeneousSchedulerCpp::allocate_block(
    uint32_t block_id,
    uint64_t size_bytes,
    float utility_score,
    bool pin
) noexcept {
    // Check if total memory budget would be exceeded
    while (budget_.current_ram_usage_bytes + size_bytes > budget_.max_ram_bytes) {
        uint32_t evicted_id = evict_lowest_utility_block();
        if (evicted_id == 0) {
            // Eviction failed (all remaining blocks are pinned or no blocks left)
            return false;
        }
    }

    // Find free slot
    for (size_t i = 0; i < MEMORY_BLOCK_CAPACITY; ++i) {
        if (!memory_blocks_[i].is_active) {
            memory_blocks_[i] = MemoryBlockDescriptorCpp{
                .block_id = block_id,
                .size_bytes = size_bytes,
                .utility_score = utility_score,
                .is_pinned = pin,
                .is_active = true
            };
            budget_.current_ram_usage_bytes += size_bytes;
            budget_.total_blocks_allocated++;
            if (pin) {
                budget_.pinned_keyframe_count++;
            }
            memory_block_count_ = std::max(memory_block_count_, i + 1);
            return true;
        }
    }

    return false; // Out of block table entries
}

bool HeterogeneousSchedulerCpp::pin_block(uint32_t block_id) noexcept {
    for (size_t i = 0; i < memory_block_count_; ++i) {
        if (memory_blocks_[i].is_active && memory_blocks_[i].block_id == block_id) {
            if (!memory_blocks_[i].is_pinned) {
                memory_blocks_[i].is_pinned = true;
                budget_.pinned_keyframe_count++;
            }
            return true;
        }
    }
    return false;
}

bool HeterogeneousSchedulerCpp::unpin_block(uint32_t block_id) noexcept {
    for (size_t i = 0; i < memory_block_count_; ++i) {
        if (memory_blocks_[i].is_active && memory_blocks_[i].block_id == block_id) {
            if (memory_blocks_[i].is_pinned) {
                memory_blocks_[i].is_pinned = false;
                if (budget_.pinned_keyframe_count > 0) {
                    budget_.pinned_keyframe_count--;
                }
            }
            return true;
        }
    }
    return false;
}

uint32_t HeterogeneousSchedulerCpp::evict_lowest_utility_block() noexcept {
    int lowest_idx = -1;
    float lowest_utility = 1e9f;

    for (size_t i = 0; i < memory_block_count_; ++i) {
        if (memory_blocks_[i].is_active && !memory_blocks_[i].is_pinned) {
            if (memory_blocks_[i].utility_score < lowest_utility) {
                lowest_utility = memory_blocks_[i].utility_score;
                lowest_idx = static_cast<int>(i);
            }
        }
    }

    if (lowest_idx >= 0) {
        auto& victim = memory_blocks_[lowest_idx];
        uint32_t evicted_id = victim.block_id;
        budget_.current_ram_usage_bytes = (budget_.current_ram_usage_bytes >= victim.size_bytes)
                                              ? budget_.current_ram_usage_bytes - victim.size_bytes
                                              : 0;
        victim.is_active = false;
        victim.block_id = 0;
        victim.size_bytes = 0;
        victim.utility_score = 0.0f;
        return evicted_id;
    }

    return 0; // No evictable unpinned block found
}

void HeterogeneousSchedulerCpp::record_stage_telemetry(const StageExecutionTelemetryCpp& telem) noexcept {
    telemetry_buffer_[telemetry_head_] = telem;
    telemetry_head_ = (telemetry_head_ + 1) % TELEMETRY_CAPACITY;
    if (telemetry_count_ < TELEMETRY_CAPACITY) {
        telemetry_count_++;
    }
}

const StageExecutionTelemetryCpp& HeterogeneousSchedulerCpp::get_telemetry(size_t index) const noexcept {
    static const StageExecutionTelemetryCpp s_empty{};
    if (index >= telemetry_count_) {
        return s_empty;
    }
    return telemetry_buffer_[index % TELEMETRY_CAPACITY];
}

void HeterogeneousSchedulerCpp::reset() noexcept {
    overload_state_ = PipelineOverloadStateCpp::NOMINAL;
    telemetry_head_ = 0;
    telemetry_count_ = 0;
    telemetry_buffer_.fill(StageExecutionTelemetryCpp{});
    memory_blocks_.fill(MemoryBlockDescriptorCpp{});
    memory_block_count_ = 0;
    budget_.current_ram_usage_bytes = 0;
    budget_.pinned_keyframe_count = 0;
    budget_.total_blocks_allocated = 0;
}

} // namespace stv::spatial
