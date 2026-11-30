#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <algorithm>

namespace stv::telemetry {

/**
 * @brief Zero-heap event telemetry record for graph node execution (Plan 18 Section 9.1).
 */
struct NodeTelemetry {
    uint64_t run_id{0};
    uint64_t graph_hash{0};
    uint32_t node_id{0};
    uint32_t device_id{0};
    uint64_t input_bytes{0};
    uint64_t output_bytes{0};
    uint64_t scratch_peak_bytes{0};
    uint64_t enqueue_ns{0};
    uint64_t execute_ns{0};
    uint64_t synchronize_ns{0};
    uint64_t transfer_in_ns{0};
    uint64_t transfer_out_ns{0};
    uint32_t cache_hits{0};
    uint32_t allocation_count{0};
    uint8_t fallback_reason{0};
    uint8_t status{0}; // 0 = Success, 1 = Degraded, 2 = Failed
};

/**
 * @brief Fixed-size zero-heap circular telemetry buffer for bounded, lock-free telemetry.
 */
template <size_t Capacity = 1024>
class BoundedTelemetryBuffer {
public:
    BoundedTelemetryBuffer() noexcept : head_(0), count_(0) {}

    void record(const NodeTelemetry& event) noexcept {
        buffer_[head_] = event;
        head_ = (head_ + 1) % Capacity;
        if (count_ < Capacity) {
            count_++;
        }
    }

    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] constexpr size_t capacity() const noexcept { return Capacity; }

    const NodeTelemetry& operator[](size_t index) const noexcept {
        return buffer_[index % Capacity];
    }

    void reset() noexcept {
        head_ = 0;
        count_ = 0;
    }

private:
    std::array<NodeTelemetry, Capacity> buffer_{};
    size_t head_{0};
    size_t count_{0};
};

} // namespace stv::telemetry
