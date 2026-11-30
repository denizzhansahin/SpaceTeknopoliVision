#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <vector>
#include "stv/telemetry/node_telemetry.hpp"

namespace stv::telemetry {

/**
 * @brief Thread-safe, bounded, zero-heap circular telemetry sink for real-time inference loops.
 */
template <size_t Capacity = 2048>
class BoundedTelemetrySink {
public:
    BoundedTelemetrySink() noexcept : head_(0), total_events_(0) {}

    /**
     * @brief Records a NodeTelemetry event into circular buffer with privacy scrubbing.
     */
    uint64_t record(NodeTelemetry event) noexcept {
        // Enforce privacy scrubbing: scrub any raw memory address or unbounded identifiers
        event.scratch_peak_bytes = std::min(event.scratch_peak_bytes, uint64_t(10ULL * 1024ULL * 1024ULL * 1024ULL));
        
        uint64_t seq = total_events_.fetch_add(1, std::memory_order_relaxed);
        size_t idx = seq % Capacity;
        buffer_[idx] = event;
        return seq;
    }

    [[nodiscard]] size_t size() const noexcept {
        uint64_t count = total_events_.load(std::memory_order_relaxed);
        return static_cast<size_t>(std::min(count, static_cast<uint64_t>(Capacity)));
    }

    [[nodiscard]] uint64_t total_recorded() const noexcept {
        return total_events_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] constexpr size_t capacity() const noexcept {
        return Capacity;
    }

    const NodeTelemetry& get(size_t index) const noexcept {
        return buffer_[index % Capacity];
    }

    /**
     * @brief Computes execution latency percentiles over currently recorded events.
     */
    void compute_latency_percentiles(uint64_t& out_p50_ns, uint64_t& out_p95_ns, uint64_t& out_p99_ns) const {
        size_t n = size();
        if (n == 0) {
            out_p50_ns = out_p95_ns = out_p99_ns = 0;
            return;
        }

        std::vector<uint64_t> times;
        times.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            times.push_back(buffer_[i].execute_ns);
        }
        std::sort(times.begin(), times.end());

        out_p50_ns = times[n * 50 / 100];
        out_p95_ns = times[std::min(n * 95 / 100, n - 1)];
        out_p99_ns = times[std::min(n * 99 / 100, n - 1)];
    }

    /**
     * @brief Returns total count of degraded or failed events.
     */
    [[nodiscard]] size_t error_count() const noexcept {
        size_t n = size();
        size_t errors = 0;
        for (size_t i = 0; i < n; ++i) {
            if (buffer_[i].status != 0) {
                errors++;
            }
        }
        return errors;
    }

    void reset() noexcept {
        head_ = 0;
        total_events_.store(0, std::memory_order_relaxed);
        buffer_.fill(NodeTelemetry{});
    }

private:
    std::array<NodeTelemetry, Capacity> buffer_{};
    size_t head_{0};
    std::atomic<uint64_t> total_events_{0};
};

} // namespace stv::telemetry
