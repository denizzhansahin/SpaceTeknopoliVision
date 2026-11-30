#pragma once

#include <atomic>
#include <array>
#include <cstdint>
#include <cstddef>
#include <chrono>
#include <utility>

namespace stv::stream {

/**
 * @brief Lock-Free Triple-Buffered Ring Queue.
 *
 * Implements a high-performance wait-free 3-buffer exchange protocol
 * using a single 32-bit atomic state word.
 *
 * State Word Bit Layout:
 * - Bits [1:0]: Index of the currently available ready buffer (0, 1, or 2).
 * - Bit [2]:    New frame flag (1 = fresh unread frame, 0 = already consumed).
 *
 * Characteristics:
 * - 100% Lock-free and wait-free atomic state transitions via CAS.
 * - Cache-line aligned (64 bytes) to prevent false sharing.
 * - Producer never waits; consumer never starves or experiences tearing.
 * - Slower consumers automatically skip dropped frames with zero latency penalty.
 * - The set {read_idx, write_idx, ready_idx} is always an invariant permutation of {0, 1, 2}.
 */
template <typename T>
class LockFreeTripleBuffer {
public:
    LockFreeTripleBuffer()
        : write_idx_(1),
          read_idx_(0),
          state_(2), // ready_idx = 2, new_flag = 0
          frames_produced_(0),
          frames_consumed_(0),
          frames_dropped_(0) {
    }

    explicit LockFreeTripleBuffer(const T& initial_val)
        : write_idx_(1),
          read_idx_(0),
          state_(2),
          frames_produced_(0),
          frames_consumed_(0),
          frames_dropped_(0) {
        buffers_[0] = initial_val;
        buffers_[1] = initial_val;
        buffers_[2] = initial_val;
    }

    ~LockFreeTripleBuffer() = default;

    // Non-copyable, non-movable to protect atomic state
    LockFreeTripleBuffer(const LockFreeTripleBuffer&) = delete;
    LockFreeTripleBuffer& operator=(const LockFreeTripleBuffer&) = delete;
    LockFreeTripleBuffer(LockFreeTripleBuffer&&) = delete;
    LockFreeTripleBuffer& operator=(LockFreeTripleBuffer&&) = delete;

    /**
     * @brief Access the producer's private write buffer.
     * Safe to mutate exclusively on the producer thread.
     */
    [[nodiscard]] T& get_write_buffer() noexcept {
        return buffers_[write_idx_];
    }

    /**
     * @brief Publish the write buffer to the ready slot atomically.
     * Atomically exchanges write_idx with ready_idx and sets new_frame bit.
     */
    void publish() noexcept {
        uint32_t cur = state_.load(std::memory_order_relaxed);
        uint32_t next = static_cast<uint32_t>((write_idx_ & 0x3) | 0x4); // bit 2 = 1

        while (!state_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            // Recompute next in case write_idx_ hasn't changed
            next = static_cast<uint32_t>((write_idx_ & 0x3) | 0x4);
        }

        // If previous state had new_flag (0x4) set, the previous frame was dropped
        if (cur & 0x4) {
            frames_dropped_.fetch_add(1, std::memory_order_relaxed);
        }

        // Producer takes ownership of the previous ready buffer
        write_idx_ = static_cast<size_t>(cur & 0x3);
        frames_produced_.fetch_add(1, std::memory_order_relaxed);
    }

    /**
     * @brief Push by value or move into write buffer and immediately publish.
     */
    void push(T value) {
        buffers_[write_idx_] = std::move(value);
        publish();
    }

    /**
     * @brief Check whether a new unconsumed frame is available in the ready slot.
     */
    [[nodiscard]] bool has_new_frame() const noexcept {
        return (state_.load(std::memory_order_acquire) & 0x4) != 0;
    }

    /**
     * @brief Swap consumer read buffer with the ready buffer if a new frame is available.
     * @return true if a fresh frame was acquired, false if no new frame was available.
     */
    bool update() noexcept {
        uint32_t cur = state_.load(std::memory_order_acquire);
        uint32_t next = 0;

        do {
            if ((cur & 0x4) == 0) {
                // No unread frame available
                return false;
            }
            // Swap ready_idx with read_idx and clear bit 2 (new_flag = 0)
            next = static_cast<uint32_t>(read_idx_ & 0x3);
        } while (!state_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));

        // Consumer takes ownership of the newly published ready buffer
        read_idx_ = static_cast<size_t>(cur & 0x3);
        frames_consumed_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    /**
     * @brief Unconditionally fetch latest buffer, even if already read once.
     */
    void force_update() noexcept {
        uint32_t cur = state_.load(std::memory_order_acquire);
        uint32_t next = 0;

        do {
            next = static_cast<uint32_t>(read_idx_ & 0x3);
        } while (!state_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));

        read_idx_ = static_cast<size_t>(cur & 0x3);
        frames_consumed_.fetch_add(1, std::memory_order_relaxed);
    }

    /**
     * @brief Access the consumer's private read buffer.
     * Safe to read exclusively on the consumer thread.
     */
    [[nodiscard]] const T& get_read_buffer() const noexcept {
        return buffers_[read_idx_];
    }

    /**
     * @brief Non-const access to consumer's buffer if consumer needs in-place overlay.
     */
    [[nodiscard]] T& get_read_buffer() noexcept {
        return buffers_[read_idx_];
    }

    // Telemetry & metrics
    [[nodiscard]] uint64_t total_produced() const noexcept {
        return frames_produced_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t total_consumed() const noexcept {
        return frames_consumed_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t total_dropped() const noexcept {
        return frames_dropped_.load(std::memory_order_relaxed);
    }

    void reset_metrics() noexcept {
        frames_produced_.store(0, std::memory_order_relaxed);
        frames_consumed_.store(0, std::memory_order_relaxed);
        frames_dropped_.store(0, std::memory_order_relaxed);
    }

private:
    // 3 physical storage slots
    std::array<T, 3> buffers_;

    // Private to producer thread
    size_t write_idx_{1};

    // Private to consumer thread
    size_t read_idx_{0};

    // Shared atomic state aligned to prevent false sharing
    // Bit 0..1: ready index (0, 1, 2)
    // Bit 2: new frame available flag
    alignas(64) std::atomic<uint32_t> state_{2};

    alignas(64) std::atomic<uint64_t> frames_produced_{0};
    alignas(64) std::atomic<uint64_t> frames_consumed_{0};
    alignas(64) std::atomic<uint64_t> frames_dropped_{0};
};

} // namespace stv::stream
