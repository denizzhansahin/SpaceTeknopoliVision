#pragma once

#include <stv/core/tensor.hpp>
#include <stv/core/status.hpp>
#include <stv/stream/triple_buffer.hpp>

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <thread>
#include <chrono>
#include <atomic>
#include <functional>

namespace stv::stream {

using Tensor = stv::core::STVTensor;
using Status = stv::core::Status;

/**
 * @brief Represents a single decoded or captured video frame.
 */
struct StreamFrame {
    uint64_t frame_id{0};
    double timestamp_ms{0.0};
    int width{0};
    int height{0};
    int channels{3}; // Default 3 (RGB)
    std::vector<uint8_t> data; // Interleaved uint8 RGB buffer: H * W * C bytes

    [[nodiscard]] bool empty() const noexcept {
        return data.empty() || width <= 0 || height <= 0;
    }

    [[nodiscard]] size_t byte_size() const noexcept {
        return static_cast<size_t>(width * height * channels);
    }

    /**
     * @brief Convert frame to normalized NCHW (1, C, H, W) float Tensor in range [0.0, 1.0].
     */
    [[nodiscard]] Tensor to_tensor(float scale = 1.0f / 255.0f, bool rgb_order = true) const;

    /**
     * @brief Create a StreamFrame from an NCHW (1, C, H, W) float Tensor in range [0.0, 1.0].
     */
    static StreamFrame from_tensor(const Tensor& tensor, uint64_t frame_id = 0, double timestamp_ms = 0.0);
};

enum class StreamSourceType {
    Synthetic,    // Built-in synthetic animation / moving box (for testing / headless)
    CameraDevice, // Webcam index (0, 1, ...)
    VideoFile,    // Local MP4/AVI/MKV video file
    RTSPStream    // Network RTSP / RTMP / HTTP video stream
};

struct StreamConfig {
    StreamSourceType source_type{StreamSourceType::Synthetic};
    std::string source_uri{"synthetic://test-pattern"};
    int target_width{640};
    int target_height{480};
    double target_fps{30.0};
    bool loop{true};
    bool auto_reconnect{true};
};

/**
 * @brief Multi-source Real-Time Stream Capturer.
 *
 * Runs an asynchronous capture loop on a dedicated std::jthread,
 * continuously populating a lock-free triple buffer.
 */
class StreamCapturer {
public:
    explicit StreamCapturer(StreamConfig config = StreamConfig{});
    ~StreamCapturer();

    // Non-copyable
    StreamCapturer(const StreamCapturer&) = delete;
    StreamCapturer& operator=(const StreamCapturer&) = delete;

    // Movable
    StreamCapturer(StreamCapturer&&) noexcept;
    StreamCapturer& operator=(StreamCapturer&&) noexcept;

    /**
     * @brief Start stream acquisition in background thread.
     */
    Status start();

    /**
     * @brief Stop stream acquisition cleanly.
     */
    void stop();

    /**
     * @brief Check if capturer is actively running.
     */
    [[nodiscard]] bool is_running() const noexcept;

    /**
     * @brief Fetch the latest ready frame from the triple buffer.
     * @param frame Output frame populated if available.
     * @return true if a fresh frame was fetched, false if no new frame since last call.
     */
    bool get_latest_frame(StreamFrame& frame);

    /**
     * @brief Read the current frame without waiting for a new one.
     */
    [[nodiscard]] const StreamFrame& current_frame() const noexcept;

    /**
     * @brief Access the underlying lock-free triple buffer directly.
     */
    [[nodiscard]] LockFreeTripleBuffer<StreamFrame>& get_buffer() noexcept {
        return buffer_;
    }

    [[nodiscard]] const StreamConfig& config() const noexcept {
        return config_;
    }

    [[nodiscard]] uint64_t frames_produced() const noexcept {
        return buffer_.total_produced();
    }

    [[nodiscard]] uint64_t frames_dropped() const noexcept {
        return buffer_.total_dropped();
    }

    /**
     * @brief Simulate camera/source hardware disconnect (SPAT-T022) and stop worker safely.
     */
    void simulate_disconnect() noexcept;

    [[nodiscard]] bool is_disconnected() const noexcept {
        return is_disconnected_.load();
    }

    /**
     * @brief Helper to generate a synthetic frame at time t.
     */
    static StreamFrame generate_synthetic_frame(int width, int height, uint64_t frame_id, double timestamp_ms);

private:
    void capture_loop(std::stop_token stop_token);

    StreamConfig config_;
    LockFreeTripleBuffer<StreamFrame> buffer_;
    std::jthread worker_thread_;
    std::atomic<bool> is_running_{false};
    std::atomic<bool> is_disconnected_{false};
};

} // namespace stv::stream
