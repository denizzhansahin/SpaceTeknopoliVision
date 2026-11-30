#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::cv {

/**
 * Configuration parameters for the adaptive Gaussian Mixture Model (MOG2).
 */
struct Mog2Params {
    int32_t history{500};             // History length used to derive default learning rate (1.0 / history)
    int32_t max_modes{5};             // Maximum Gaussian mixture components per pixel [1..5]
    float var_threshold{16.0f};       // Mahalanobis distance squared threshold per channel
    float background_ratio{0.7f};     // Cumulative weight threshold T_B for background components
    float var_init{15.0f * 15.0f};    // Initial variance for newly spawned Gaussian components
    float var_min{4.0f};              // Lower bound for variance to prevent singularity
    float var_max{5000.0f};           // Upper bound for variance
    float complexity_prior{0.005f};   // Negative log-prior complexity penalty (c_T) for automatic mode pruning
    bool detect_shadows{true};        // Enable chromaticity/brightness shadow classification
    uint8_t shadow_value{127};        // Output mask value for detected shadows (e.g. 127)
    float shadow_ratio_min{0.5f};     // Lower bound of brightness attenuation factor tau_1
    float shadow_ratio_max{0.95f};    // Upper bound of brightness attenuation factor tau_2
    float shadow_var_factor{2.0f};    // Variance multiplier threshold for shadow chromaticity match
};

/**
 * High-performance, stream-isolated adaptive Gaussian Mixture Model (MOG2) Background Subtractor.
 * Implements Zivkovic's improved variable-mode density estimator with zero runtime allocations.
 */
class Mog2BackgroundSubtractor {
public:
    explicit Mog2BackgroundSubtractor(const Mog2Params& params = {});
    ~Mog2BackgroundSubtractor() = default;

    // Disallow copy to prevent accidental large state duplications; allow move
    Mog2BackgroundSubtractor(const Mog2BackgroundSubtractor&) = delete;
    Mog2BackgroundSubtractor& operator=(const Mog2BackgroundSubtractor&) = delete;
    Mog2BackgroundSubtractor(Mog2BackgroundSubtractor&&) noexcept = default;
    Mog2BackgroundSubtractor& operator=(Mog2BackgroundSubtractor&&) noexcept = default;

    /**
     * Process an input video frame, updates the background model state, and produces the foreground mask.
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
     * Reconstructs the estimated static background image by sampling the leading mode of each pixel.
     * Output buffer must have size matching current width * height * channels.
     */
    void get_background_image(ImageView<uint8_t>& bg_image) const;

    /**
     * Resets the background model state (clears all learned components).
     */
    void reset() noexcept;

    [[nodiscard]] size_t memory_bytes() const noexcept;
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] int32_t width() const noexcept { return width_; }
    [[nodiscard]] int32_t height() const noexcept { return height_; }
    [[nodiscard]] int32_t channels() const noexcept { return channels_; }

private:
    struct GaussianMode {
        float weight{0.0f};
        float mean[3]{0.0f, 0.0f, 0.0f};
        float variance{0.0f};
    };

    void initialize(int32_t w, int32_t h, int32_t c);

    Mog2Params params_;
    int32_t width_{0};
    int32_t height_{0};
    int32_t channels_{0};
    bool initialized_{false};

    // Continuous flat memory buffers for cache-friendly sequential scanning
    std::vector<GaussianMode> modes_;      // width * height * max_modes
    std::vector<uint8_t> mode_counts_;     // width * height (number of active modes [1..max_modes])
};

} // namespace stv::cv
