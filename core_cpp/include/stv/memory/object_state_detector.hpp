// core_cpp/include/stv/memory/object_state_detector.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string_view>

namespace stv::memory {

/**
 * @brief Discrete display and physical appearance states for objects with screens/surfaces.
 * Conforms to Planlama-19 Section 15.1, Section 15.4 & Section 24 Faz 15.
 */
enum class DisplayStateEnum : uint8_t {
    SCREEN_OFF = 0,
    SCREEN_ON_UNKNOWN = 1,
    NOTIFICATION_ACTIVE = 2,
    INCOMING_CALL_CANDIDATE = 3,
    OTHER_UI = 4,
    UNREADABLE_GLARE_BLUR = 5
};

[[nodiscard]] constexpr std::string_view to_string(DisplayStateEnum state) noexcept {
    switch (state) {
        case DisplayStateEnum::SCREEN_OFF: return "SCREEN_OFF";
        case DisplayStateEnum::SCREEN_ON_UNKNOWN: return "SCREEN_ON_UNKNOWN";
        case DisplayStateEnum::NOTIFICATION_ACTIVE: return "NOTIFICATION_ACTIVE";
        case DisplayStateEnum::INCOMING_CALL_CANDIDATE: return "INCOMING_CALL_CANDIDATE";
        case DisplayStateEnum::OTHER_UI: return "OTHER_UI";
        case DisplayStateEnum::UNREADABLE_GLARE_BLUR: return "UNREADABLE_GLARE_BLUR";
        default: return "UNKNOWN";
    }
}

inline std::ostream& operator<<(std::ostream& os, DisplayStateEnum state) {
    return os << to_string(state);
}

/**
 * @brief Zero-heap metrics capturing photometric, structural and illumination change.
 */
struct CropChangeMetrics {
    float pixel_diff{0.0f};       // Mean normalized absolute difference in [0, 1]
    float structure_diff{0.0f};   // Gradient/edge magnitude difference in [0, 1]
    float mean_brightness{0.0f};  // Normalized mean luminance in [0, 1]
    float glare_ratio{0.0f};      // Fraction of pixels saturated (> 0.95 luminance)
    float composite_score{0.0f};  // Composite D_t change score
    bool is_glare_corrupted{false};
};

/**
 * @brief Discrete probability distribution across the 6 supported states.
 */
struct StateLikelihoodVector {
    static constexpr size_t kNumStates = 6;
    std::array<float, kNumStates> probabilities{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    [[nodiscard]] DisplayStateEnum argmax() const noexcept {
        size_t best_idx = 0;
        float best_val = probabilities[0];
        for (size_t i = 1; i < kNumStates; ++i) {
            if (probabilities[i] > best_val) {
                best_val = probabilities[i];
                best_idx = i;
            }
        }
        return static_cast<DisplayStateEnum>(best_idx);
    }

    [[nodiscard]] float max_prob() const noexcept {
        return *std::max_element(probabilities.begin(), probabilities.end());
    }

    void normalize() noexcept {
        float sum = 0.0f;
        for (float p : probabilities) sum += p;
        if (sum > 1e-6f) {
            float inv = 1.0f / sum;
            for (float& p : probabilities) p *= inv;
        } else {
            probabilities.fill(1.0f / static_cast<float>(kNumStates));
        }
    }
};

/**
 * @brief Zero-heap C++20 object state and change detector.
 */
class ObjectStateDetector {
public:
    /**
     * @brief Computes photometric, edge, and glare differences between two aligned crops.
     */
    static CropChangeMetrics compute_crop_change(
        const uint8_t* prev_crop,
        const uint8_t* curr_crop,
        size_t width,
        size_t height,
        size_t channels = 3
    ) noexcept;

    /**
     * @brief Evaluates instantaneous observation likelihood for display states.
     */
    static StateLikelihoodVector infer_crop_state(
        const uint8_t* crop,
        size_t width,
        size_t height,
        size_t channels = 3,
        bool has_call_ui_hints = false,
        bool has_notification_hints = false
    ) noexcept;

    /**
     * @brief HMM state update combining prior belief with observation likelihood.
     * Prevents runaway confidence on repeated identical frames via temporal damping.
     */
    static StateLikelihoodVector update_hmm(
        const StateLikelihoodVector& prior,
        const StateLikelihoodVector& observation,
        float transition_stickiness = 0.85f,
        float temporal_damping = 0.90f
    ) noexcept;
};

} // namespace stv::memory
