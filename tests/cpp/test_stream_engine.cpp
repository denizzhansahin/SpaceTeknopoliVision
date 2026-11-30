#include "test_framework.hpp"
#include <stv/stream/triple_buffer.hpp>
#include <stv/stream/stream_capturer.hpp>
#include <stv/stream/overlay_renderer.hpp>

#include <thread>
#include <vector>
#include <cmath>
#include <chrono>

using namespace stv::stream;

STV_TEST(StreamEngine, TripleBufferLockFreeBasics) {
    LockFreeTripleBuffer<int> tb(0);

    // Initial state: no unread frame
    ASSERT_FALSE(tb.has_new_frame());
    ASSERT_FALSE(tb.update());

    // Producer publishes 42
    tb.push(42);
    ASSERT_TRUE(tb.has_new_frame());
    ASSERT_EQ(tb.total_produced(), 1ULL);

    // Consumer reads
    ASSERT_TRUE(tb.update());
    ASSERT_EQ(tb.get_read_buffer(), 42);
    ASSERT_FALSE(tb.has_new_frame());
    ASSERT_EQ(tb.total_consumed(), 1ULL);

    // Multiple rapid producer writes without consumer reading (tests frame dropping)
    for (int i = 1; i <= 5; ++i) {
        tb.push(100 + i);
    }

    // Produced 1 + 5 = 6 frames
    ASSERT_EQ(tb.total_produced(), 6ULL);
    // Dropped 4 intermediate frames
    ASSERT_EQ(tb.total_dropped(), 4ULL);

    // Consumer reads latest frame
    ASSERT_TRUE(tb.update());
    ASSERT_EQ(tb.get_read_buffer(), 105);
    ASSERT_FALSE(tb.has_new_frame());
}

STV_TEST(StreamEngine, TripleBufferConcurrentStress) {
    LockFreeTripleBuffer<uint64_t> tb(0);
    constexpr uint64_t TOTAL_FRAMES = 5000;

    std::atomic<bool> producer_done{false};

    // Producer thread
    std::jthread producer([&](std::stop_token) {
        for (uint64_t i = 1; i <= TOTAL_FRAMES; ++i) {
            tb.push(i);
            // Slight synthetic delay
            if (i % 100 == 0) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true);
    });

    // Consumer thread
    uint64_t last_val = 0;
    while (!producer_done.load() || tb.has_new_frame()) {
        if (tb.update()) {
            uint64_t val = tb.get_read_buffer();
            // Value must be strictly monotonically non-decreasing
            ASSERT_TRUE(val >= last_val);
            last_val = val;
        } else {
            std::this_thread::yield();
        }
    }

    producer.join();

    ASSERT_EQ(tb.total_produced(), TOTAL_FRAMES);
    ASSERT_EQ(tb.total_consumed() + tb.total_dropped(), TOTAL_FRAMES);
}

STV_TEST(StreamEngine, StreamCapturerLifecycleAndTensorConversion) {
    StreamConfig config;
    config.source_type = StreamSourceType::Synthetic;
    config.target_width = 128;
    config.target_height = 96;
    config.target_fps = 100.0; // Fast for testing

    StreamCapturer capturer(config);
    ASSERT_FALSE(capturer.is_running());

    auto status = capturer.start();
    ASSERT_TRUE(status.is_ok());
    ASSERT_TRUE(capturer.is_running());

    // Wait briefly for at least a couple frames
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    StreamFrame frame;
    bool got_frame = capturer.get_latest_frame(frame);
    ASSERT_TRUE(got_frame);
    ASSERT_FALSE(frame.empty());
    ASSERT_EQ(frame.width, 128);
    ASSERT_EQ(frame.height, 96);
    ASSERT_EQ(frame.channels, 3);
    ASSERT_EQ(frame.data.size(), static_cast<size_t>(128 * 96 * 3));

    // Convert frame to Tensor
    auto tensor = frame.to_tensor(1.0f / 255.0f);
    ASSERT_EQ(tensor.dim(), 4);
    ASSERT_EQ(tensor.shape()[0], 1);
    ASSERT_EQ(tensor.shape()[1], 3);
    ASSERT_EQ(tensor.shape()[2], 96);
    ASSERT_EQ(tensor.shape()[3], 128);

    // Convert back from Tensor to StreamFrame
    auto roundtrip_frame = StreamFrame::from_tensor(tensor, frame.frame_id, frame.timestamp_ms);
    ASSERT_EQ(roundtrip_frame.width, 128);
    ASSERT_EQ(roundtrip_frame.height, 96);
    ASSERT_EQ(roundtrip_frame.channels, 3);

    // Check pixel error tolerance
    int max_err = 0;
    for (size_t i = 0; i < frame.data.size(); ++i) {
        int diff = std::abs(static_cast<int>(frame.data[i]) - static_cast<int>(roundtrip_frame.data[i]));
        if (diff > max_err) {
            max_err = diff;
        }
    }
    ASSERT_TRUE(max_err <= 1); // Exact within rounding

    capturer.stop();
    ASSERT_FALSE(capturer.is_running());
}

STV_TEST(StreamEngine, OverlayRendererBoxesAndMaskBlending) {
    StreamFrame frame;
    frame.width = 100;
    frame.height = 100;
    frame.channels = 3;
    frame.data.assign(100 * 100 * 3, 100); // Uniform gray (100, 100, 100)

    OverlayRenderer renderer;

    // 1. Test Segmentation Mask Alpha Blending with alpha = 0.4
    // Pixel formula: (1 - 0.4) * 100 + 0.4 * 200 = 60 + 80 = 140
    SegmentationMask mask;
    mask.width = 100;
    mask.height = 100;
    mask.color = {0, 200, 0};
    mask.alpha = 0.4f;
    mask.probabilities.assign(100 * 100, 1.0f); // 100% foreground mask

    renderer.blend_mask(frame, mask);

    // Check center pixel
    size_t center_idx = (50 * 100 + 50) * 3;
    uint8_t r = frame.data[center_idx + 0];
    uint8_t g = frame.data[center_idx + 1];
    uint8_t b = frame.data[center_idx + 2];

    // R = 0.6 * 100 + 0.4 * 0 = 60
    // G = 0.6 * 100 + 0.4 * 200 = 140
    // B = 0.6 * 100 + 0.4 * 0 = 60
    ASSERT_NEAR(static_cast<double>(r), 60.0, 2.0);
    ASSERT_NEAR(static_cast<double>(g), 140.0, 2.0);
    ASSERT_NEAR(static_cast<double>(b), 60.0, 2.0);

    // 2. Test Detection Box Rendering
    DetectionBox box;
    box.x1 = 20.0f;
    box.y1 = 20.0f;
    box.x2 = 60.0f;
    box.y2 = 60.0f;
    box.class_id = 0;
    box.confidence = 0.95f;
    box.class_name = "target";

    std::array<uint8_t, 3> box_color = {255, 0, 0};
    renderer.draw_box(frame, box, box_color, 2);

    // Check that border pixels are red
    size_t top_border_idx = (20 * 100 + 30) * 3;
    ASSERT_EQ(frame.data[top_border_idx + 0], 255);
    ASSERT_EQ(frame.data[top_border_idx + 1], 0);
    ASSERT_EQ(frame.data[top_border_idx + 2], 0);
}
