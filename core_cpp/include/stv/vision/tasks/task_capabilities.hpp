#pragma once

#include <cstdint>

namespace stv::vision {

/**
 * Bitmask flags for standard vision tasks.
 */
enum class TaskKind : uint32_t {
    None           = 0,
    Detection      = 1u << 0,
    Segmentation   = 1u << 1,
    Classification = 1u << 2,
    Keypoints      = 1u << 3,
    Depth          = 1u << 4,
    Anomaly        = 1u << 5,
    Retrieval      = 1u << 6,
    OpenVocabulary = 1u << 7,
    Panoptic       = 1u << 8,
    Semantic       = 1u << 9,
    OCR            = 1u << 10,
    VideoTracking  = 1u << 11,
    All            = 0xFFFFFFFFu
};

inline constexpr TaskKind operator|(TaskKind a, TaskKind b) noexcept {
    return static_cast<TaskKind>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

inline constexpr TaskKind operator&(TaskKind a, TaskKind b) noexcept {
    return static_cast<TaskKind>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

/**
 * Universal capability descriptors for vision models and tasks.
 */
struct TaskCapabilities {
    uint32_t schema_version{1};
    bool supports_batch{true};
    bool supports_dynamic_shape{true};
    bool has_stream_state{false};
    uint64_t estimated_state_bytes{0};
    uint32_t supported_tasks_mask{static_cast<uint32_t>(TaskKind::Detection)};

    [[nodiscard]] constexpr bool supports_task(TaskKind task) const noexcept {
        return (supported_tasks_mask & static_cast<uint32_t>(task)) != 0;
    }

    [[nodiscard]] constexpr bool supports_detection() const noexcept {
        return supports_task(TaskKind::Detection);
    }

    [[nodiscard]] constexpr bool supports_segmentation() const noexcept {
        return supports_task(TaskKind::Segmentation);
    }

    [[nodiscard]] constexpr bool supports_classification() const noexcept {
        return supports_task(TaskKind::Classification);
    }

    [[nodiscard]] constexpr bool supports_keypoints() const noexcept {
        return supports_task(TaskKind::Keypoints);
    }

    [[nodiscard]] constexpr bool supports_retrieval() const noexcept {
        return supports_task(TaskKind::Retrieval);
    }

    [[nodiscard]] constexpr bool supports_semantic() const noexcept {
        return supports_task(TaskKind::Semantic);
    }

    [[nodiscard]] constexpr bool supports_panoptic() const noexcept {
        return supports_task(TaskKind::Panoptic);
    }

    [[nodiscard]] constexpr bool supports_depth() const noexcept {
        return supports_task(TaskKind::Depth);
    }

    [[nodiscard]] constexpr bool supports_anomaly() const noexcept {
        return supports_task(TaskKind::Anomaly);
    }

    [[nodiscard]] constexpr bool supports_ocr() const noexcept {
        return supports_task(TaskKind::OCR);
    }

    [[nodiscard]] constexpr bool supports_video() const noexcept {
        return supports_task(TaskKind::VideoTracking);
    }
};

} // namespace stv::vision
