#pragma once

#include <chrono>
#include "stv/cv/types.hpp"
#include "stv/vision/tasks/task_status.hpp"
#include "stv/vision/tasks/task_capabilities.hpp"
#include "stv/vision/tasks/task_contracts.hpp"

namespace stv::vision {

/**
 * Universal abstract interface for vision task execution in C++20.
 * Guarantees zero heap allocation on execution path via ScratchArena.
 */
class ITaskModel {
public:
    virtual ~ITaskModel() = default;

    /**
     * Queries model capabilities (supported tasks, batching, dynamic shapes).
     */
    [[nodiscard]] virtual TaskCapabilities capabilities() const noexcept = 0;

    /**
     * Validates input dimensions, channels, strides, and coordinate frames.
     */
    [[nodiscard]] virtual TaskStatus validate_input(const TaskInputView& in) const noexcept {
        return in.validate();
    }

    /**
     * Executes the task on the borrowed input view, storing results in out.
     */
    [[nodiscard]] virtual TaskStatus run(
        const TaskInputView& in,
        TaskOutputView& out,
        stv::cv::ScratchArena& arena
    ) noexcept = 0;
};

/**
 * Deterministic reference detection model for validation and testing.
 */
class ReferenceDetectionModel : public ITaskModel {
private:
    TaskCapabilities caps_{};

public:
    ReferenceDetectionModel() noexcept {
        caps_.schema_version = 1;
        caps_.supports_batch = true;
        caps_.supports_dynamic_shape = true;
        caps_.has_stream_state = false;
        caps_.estimated_state_bytes = 0;
        caps_.supported_tasks_mask = static_cast<uint32_t>(TaskKind::Detection);
    }

    [[nodiscard]] TaskCapabilities capabilities() const noexcept override {
        return caps_;
    }

    [[nodiscard]] TaskStatus run(
        const TaskInputView& in,
        TaskOutputView& out,
        stv::cv::ScratchArena& arena
    ) noexcept override {
        auto t0 = std::chrono::steady_clock::now();

        TaskStatus v_status = validate_input(in);
        if (!v_status.ok()) {
            return v_status;
        }

        if (out.task_kind != TaskKind::Detection) {
            return TaskStatus::UnsupportedTask("Model only supports TaskKind::Detection");
        }

        // Allocate scratch buffer from arena for pre-filtering
        size_t scratch_size = static_cast<size_t>(in.width) * sizeof(float);
        void* scratch = arena.allocate(scratch_size);
        if (scratch == nullptr) {
            return TaskStatus::OutOfMemory("Insufficient ScratchArena memory for detection working set");
        }

        // Generate synthetic reference detection for testing
        float x1 = static_cast<float>(in.width) * 0.1f;
        float y1 = static_cast<float>(in.height) * 0.1f;
        float x2 = static_cast<float>(in.width) * 0.9f;
        float y2 = static_cast<float>(in.height) * 0.9f;
        float score = 0.95f;
        int32_t label = 1;

        if (!out.detection.append(x1, y1, x2, y2, score, label)) {
            return TaskStatus::OutOfMemory("Detection output capacity exceeded");
        }

        auto t1 = std::chrono::steady_clock::now();
        uint64_t dur_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        out.diagnostics.latency_ns = dur_ns;
        out.diagnostics.peak_scratch_bytes = arena.used_bytes();
        out.diagnostics.device_name = "cpu_ref";
        out.diagnostics.used_fallback = false;

        return TaskStatus::Ok();
    }
};

} // namespace stv::vision
