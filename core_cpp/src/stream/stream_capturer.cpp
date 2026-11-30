#include <stv/stream/stream_capturer.hpp>
#include <stv/core/tensor.hpp>
#include <stv/core/status.hpp>

#include <cmath>
#include <algorithm>
#include <chrono>

namespace stv::stream {

Tensor StreamFrame::to_tensor(float scale, bool rgb_order) const {
    if (empty()) {
        return Tensor();
    }

    const int64_t n = 1;
    const int64_t c = static_cast<int64_t>(channels);
    const int64_t h = static_cast<int64_t>(height);
    const int64_t w = static_cast<int64_t>(width);

    Tensor tensor({n, c, h, w}, stv::core::DataType::kFloat32);
    float* out_ptr = tensor.data<float>();

    for (int64_t ch = 0; ch < c; ++ch) {
        int64_t src_ch = rgb_order ? ch : (c - 1 - ch);
        for (int64_t y = 0; y < h; ++y) {
            for (int64_t x = 0; x < w; ++x) {
                size_t in_idx = static_cast<size_t>((y * w + x) * c + src_ch);
                size_t out_idx = static_cast<size_t>((ch * h + y) * w + x);
                out_ptr[out_idx] = static_cast<float>(data[in_idx]) * scale;
            }
        }
    }

    return tensor;
}

StreamFrame StreamFrame::from_tensor(const Tensor& tensor, uint64_t frame_id, double timestamp_ms) {
    StreamFrame frame;
    frame.frame_id = frame_id;
    frame.timestamp_ms = timestamp_ms;

    const auto& shape = tensor.shape();
    if (tensor.dim() == 4) {
        frame.channels = static_cast<int>(shape[1]);
        frame.height = static_cast<int>(shape[2]);
        frame.width = static_cast<int>(shape[3]);
    } else if (tensor.dim() == 3) {
        frame.channels = static_cast<int>(shape[0]);
        frame.height = static_cast<int>(shape[1]);
        frame.width = static_cast<int>(shape[2]);
    } else {
        return frame;
    }

    size_t total_bytes = frame.byte_size();
    frame.data.resize(total_bytes);

    const float* in_ptr = tensor.data<float>();
    const int64_t h = static_cast<int64_t>(frame.height);
    const int64_t w = static_cast<int64_t>(frame.width);
    const int64_t c = static_cast<int64_t>(frame.channels);

    for (int64_t ch = 0; ch < c; ++ch) {
        for (int64_t y = 0; y < h; ++y) {
            for (int64_t x = 0; x < w; ++x) {
                size_t in_idx = static_cast<size_t>((ch * h + y) * w + x);
                size_t out_idx = static_cast<size_t>((y * w + x) * c + ch);

                float val = in_ptr[in_idx];
                // Support both [0, 1] and [0, 255] normalized ranges
                if (val <= 1.0f) {
                    val *= 255.0f;
                }
                val = std::clamp(val, 0.0f, 255.0f);
                frame.data[out_idx] = static_cast<uint8_t>(val);
            }
        }
    }

    return frame;
}

StreamFrame StreamCapturer::generate_synthetic_frame(int width, int height, uint64_t frame_id, double timestamp_ms) {
    StreamFrame frame;
    frame.frame_id = frame_id;
    frame.timestamp_ms = timestamp_ms;
    frame.width = width;
    frame.height = height;
    frame.channels = 3;
    frame.data.resize(static_cast<size_t>(width * height * 3));

    // Dynamic background with moving patterns
    float t = static_cast<float>(frame_id) * 0.05f;
    int cx = static_cast<int>((width / 2) + (width / 4) * std::sin(t));
    int cy = static_cast<int>((height / 2) + (height / 4) * std::cos(t));
    int box_size = 40;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = static_cast<size_t>((y * width + x) * 3);

            // Background subtle gradient
            uint8_t r = static_cast<uint8_t>((x * 255) / width);
            uint8_t g = static_cast<uint8_t>((y * 255) / height);
            uint8_t b = static_cast<uint8_t>(128 + 64 * std::sin(static_cast<float>(x + y) * 0.02f));

            // Draw moving synthetic target (bounding box region)
            if (std::abs(x - cx) < box_size && std::abs(y - cy) < box_size) {
                // Inverted bright target
                r = 255;
                g = 220;
                b = 30;
            }

            frame.data[idx + 0] = r;
            frame.data[idx + 1] = g;
            frame.data[idx + 2] = b;
        }
    }

    return frame;
}

StreamCapturer::StreamCapturer(StreamConfig config)
    : config_(std::move(config)), is_running_(false) {
}

StreamCapturer::~StreamCapturer() {
    stop();
}

StreamCapturer::StreamCapturer(StreamCapturer&& other) noexcept
    : config_(std::move(other.config_)),
      buffer_(),
      is_running_(other.is_running_.load()) {
    other.stop();
}

StreamCapturer& StreamCapturer::operator=(StreamCapturer&& other) noexcept {
    if (this != &other) {
        stop();
        config_ = std::move(other.config_);
        other.stop();
    }
    return *this;
}

Status StreamCapturer::start() {
    if (is_running_.load()) {
        return Status::OK();
    }

    is_disconnected_.store(false);
    is_running_.store(true);
    worker_thread_ = std::jthread([this](std::stop_token st) {
        capture_loop(st);
    });

    return Status::OK();
}

void StreamCapturer::stop() {
    is_running_.store(false);
    if (worker_thread_.joinable()) {
        worker_thread_.request_stop();
        worker_thread_.join();
    }
}

void StreamCapturer::simulate_disconnect() noexcept {
    is_disconnected_.store(true);
    stop();
}

bool StreamCapturer::is_running() const noexcept {
    return is_running_.load();
}

bool StreamCapturer::get_latest_frame(StreamFrame& frame) {
    if (buffer_.update()) {
        frame = buffer_.get_read_buffer();
        return true;
    }
    return false;
}

const StreamFrame& StreamCapturer::current_frame() const noexcept {
    return buffer_.get_read_buffer();
}

void StreamCapturer::capture_loop(std::stop_token stop_token) {
    uint64_t current_id = 0;
    const double frame_interval_ms = (config_.target_fps > 0.0) ? (1000.0 / config_.target_fps) : 33.333;
    auto start_time = std::chrono::steady_clock::now();

    while (!stop_token.stop_requested() && is_running_.load()) {
        auto frame_start = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(frame_start - start_time).count();

        // Generate or capture next frame into producer write buffer
        StreamFrame& write_buf = buffer_.get_write_buffer();
        write_buf = generate_synthetic_frame(config_.target_width, config_.target_height, current_id++, elapsed_ms);

        // Atomically publish
        buffer_.publish();

        // Frame rate limiter
        auto frame_end = std::chrono::steady_clock::now();
        double compute_ms = std::chrono::duration<double, std::milli>(frame_end - frame_start).count();
        double sleep_ms = frame_interval_ms - compute_ms;

        if (sleep_ms > 0.5) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
        }
    }
}

} // namespace stv::stream
