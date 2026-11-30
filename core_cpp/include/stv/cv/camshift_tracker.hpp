#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cmath>

namespace stv::cv {

/**
 * Upright rectangular region of interest bounding box (x, y, width, height).
 */
struct TrackerRect {
    int32_t x{0};
    int32_t y{0};
    int32_t width{0};
    int32_t height{0};

    constexpr TrackerRect() noexcept = default;
    constexpr TrackerRect(int32_t px, int32_t py, int32_t pw, int32_t ph) noexcept
        : x(px), y(py), width(pw), height(ph) {}

    [[nodiscard]] constexpr bool empty() const noexcept {
        return width <= 0 || height <= 0;
    }

    [[nodiscard]] constexpr int32_t area() const noexcept {
        return width * height;
    }
};

/**
 * Configuration parameters for MeanShift and CamShift tracking.
 */
struct TrackerParams {
    int32_t num_bins{16};          // Number of histogram bins per channel (e.g. 16 or 32)
    int32_t max_iterations{20};    // Max MeanShift iterations per frame
    float epsilon{0.5f};           // Convergence displacement threshold (pixels)
    float min_area{16.0f};         // Minimum valid target window area
    float max_area{1e7f};          // Maximum valid target window area
    float min_confidence{0.15f};   // Bhattacharyya threshold below which target is flagged lost
};

/**
 * Output result from a tracking iteration.
 */
struct TrackingResult {
    TrackerRect window{0, 0, 0, 0}; // Upright search window for the next frame
    RotatedRect box;                // Continuously adapted oriented bounding ellipse
    float confidence{0.0f};         // Bhattacharyya similarity score [0.0, 1.0]
    bool tracked{false};            // True if target is present, false if occluded or lost
    int32_t iterations{0};          // Number of MeanShift iterations taken to converge
};

/**
 * Standalone MeanShift algorithm.
 * Moves search window to the center of mass in prob_map until convergence.
 */
int32_t run_mean_shift(
    const float* prob_map,
    int32_t width,
    int32_t height,
    TrackerRect& window,
    int32_t max_iter = 20,
    float eps = 0.5f
);

/**
 * Standalone CamShift algorithm.
 * Runs MeanShift to convergence, then computes 2nd central moments to adapt window size and angle.
 */
RotatedRect run_cam_shift(
    const float* prob_map,
    int32_t width,
    int32_t height,
    TrackerRect& window,
    int32_t max_iter = 20,
    float eps = 0.5f
);

/**
 * State-preserving Color/Histogram Probability Tracker.
 * Integrates reference model extraction, probability backprojection, and CamShift tracking.
 */
class ColorHistogramTracker {
public:
    ColorHistogramTracker() = default;
    ~ColorHistogramTracker() = default;

    /**
     * Initializes tracker with a target region in the initial frame.
     */
    bool init(
        const uint8_t* image,
        int32_t width,
        int32_t height,
        int32_t channels,
        TrackerRect roi,
        const TrackerParams& params = TrackerParams{}
    );

    /**
     * Processes a new frame, computes backprojection, and adapts target window.
     */
    TrackingResult update(
        const uint8_t* image,
        int32_t width,
        int32_t height,
        int32_t channels
    );

    /**
     * Computes backprojection probability map for any image given the target histogram.
     */
    void compute_backprojection(
        const uint8_t* image,
        int32_t width,
        int32_t height,
        int32_t channels,
        std::vector<float>& backproj_out
    ) const;

    [[nodiscard]] const std::vector<float>& target_histogram() const noexcept {
        return model_hist_;
    }

    [[nodiscard]] const TrackerRect& current_window() const noexcept {
        return current_window_;
    }

    [[nodiscard]] bool is_initialized() const noexcept {
        return initialized_;
    }

    void reset() noexcept {
        initialized_ = false;
        model_hist_.clear();
        current_window_ = TrackerRect{};
    }

private:
    TrackerParams params_{};
    std::vector<float> model_hist_;
    TrackerRect current_window_{0, 0, 0, 0};
    int32_t channels_{1};
    bool initialized_{false};
};

} // namespace stv::cv
