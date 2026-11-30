#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * Configuration parameters for the non-parametric KNN Background Subtractor.
 */
struct KnnBgParams {
    int32_t history{500};             // History length used to derive default learning rate (1.0 / history)
    int32_t num_samples{16};          // Number of historical sample slots stored per pixel (N)
    float dist_threshold{20.0f};      // Euclidean distance threshold (R) per pixel channel
    int32_t k_matches{2};             // Minimum matching sample consensus count (Q) to declare background
    bool detect_shadows{true};        // Enable shadow classification
    uint8_t shadow_value{127};        // Output mask value for detected shadows (e.g. 127)
    float shadow_ratio_min{0.5f};     // Lower bound of brightness attenuation factor tau_1
    float shadow_ratio_max{0.95f};    // Upper bound of brightness attenuation factor tau_2
    uint32_t seed{42};                // Deterministic PRNG seed for isolated stream reproducibility
};

/**
 * High-performance, stream-isolated Non-Parametric K-Nearest Neighbors (KNN) Background Subtractor.
 * Features early-exit distance checking, circular/subsampled sample replacement, and zero runtime allocations.
 */
class KnnBackgroundSubtractor {
public:
    explicit KnnBackgroundSubtractor(const KnnBgParams& params = {});
    ~KnnBackgroundSubtractor() = default;

    // Disallow copy to prevent accidental large state duplications; allow move
    KnnBackgroundSubtractor(const KnnBackgroundSubtractor&) = delete;
    KnnBackgroundSubtractor& operator=(const KnnBackgroundSubtractor&) = delete;
    KnnBackgroundSubtractor(KnnBackgroundSubtractor&&) noexcept = default;
    KnnBackgroundSubtractor& operator=(KnnBackgroundSubtractor&&) noexcept = default;

    /**
     * Process an input video frame, updates the non-parametric sample history, and produces the foreground mask.
     * Mask pixel values: 0 = Background, 127 = Shadow (if enabled), 255 = Foreground.
     *
     * Parameters:
     *   frame: Input image (GRAY8 or RGB888/BGR888, 1 or 3 channels).
     *   fg_mask: Destination single-channel mask (width x height, GRAY8).
     *   learning_rate: If < 0, defaults to (1.0 / params.history). Set to 0 to freeze model.
     */
    void apply(
        const ImageView<const uint8_t>& frame,
        ImageView<uint8_t>& fg_mask,
        float learning_rate = -1.0f
    );

    /**
     * Convenience vector-based overload. Allocates and returns mask vector of size width * height.
     */
    std::vector<uint8_t> apply(
        const uint8_t* frame_data,
        int32_t width,
        int32_t height,
        int32_t channels,
        float learning_rate = -1.0f
    );

    /**
     * Reconstructs the estimated static background image by median/average across stored samples.
     * Output buffer must have size matching current width * height * channels.
     */
    void get_background_image(ImageView<uint8_t>& bg_image) const;

    /**
     * Resets the background model state (clears all sample buffers).
     */
    void reset() noexcept;

    [[nodiscard]] size_t memory_bytes() const noexcept;
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] int32_t width() const noexcept { return width_; }
    [[nodiscard]] int32_t height() const noexcept { return height_; }
    [[nodiscard]] int32_t channels() const noexcept { return channels_; }

private:
    void initialize(int32_t w, int32_t h, int32_t c);
    uint32_t next_random() noexcept;

    KnnBgParams params_;
    int32_t width_{0};
    int32_t height_{0};
    int32_t channels_{0};
    bool initialized_{false};
    uint32_t rng_state_{42};

    // Stored historical pixel samples: width * height * num_samples * channels
    std::vector<uint8_t> samples_;
    // Circular replacement slot index per pixel: width * height
    std::vector<uint8_t> slot_indices_;
};

} // namespace stv::cv
