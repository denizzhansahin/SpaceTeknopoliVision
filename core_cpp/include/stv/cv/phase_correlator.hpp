#pragma once

#include "stv/cv/types.hpp"
#include <cstdint>

namespace stv::cv {

/**
 * Configuration parameters for Fourier-based Phase Correlation.
 */
struct PhaseCorrelationParams {
    bool use_hann_window{true};   // Apply 2D Hann window to reduce edge discontinuity leakage
    bool subtract_mean{true};      // Subtract local spatial mean (DC component removal)
    bool subpixel{true};           // Perform 2D parabolic subpixel peak refinement
    float epsilon{1e-5f};          // Regularization term in cross-power spectrum denominator
};

/**
 * Result of Phase Correlation translation estimation.
 */
struct PhaseCorrelationResult {
    float shift_x{0.0f};          // Horizontal shift (dx) from image a to image b
    float shift_y{0.0f};          // Vertical shift (dy) from image a to image b
    float response{0.0f};         // Correlation peak confidence score [0.0, 1.0]
};

/**
 * Fourier Phase Correlation translation estimation engine.
 * Computes subpixel shifts between two consecutive frames using Fourier phase spectrum.
 */
class PhaseCorrelator {
public:
    /**
     * Estimates rigid 2D translation (shift_x, shift_y) between two float images.
     */
    [[nodiscard]] static PhaseCorrelationResult estimate(
        const float* a,
        const float* b,
        int32_t width,
        int32_t height,
        const PhaseCorrelationParams& params = {}
    );

    /**
     * ImageView float overload.
     */
    [[nodiscard]] static PhaseCorrelationResult estimate(
        const ImageView<const float>& a,
        const ImageView<const float>& b,
        const PhaseCorrelationParams& params = {}
    );

    /**
     * Grayscale uint8 frame overload.
     */
    [[nodiscard]] static PhaseCorrelationResult estimate(
        const uint8_t* a,
        const uint8_t* b,
        int32_t width,
        int32_t height,
        const PhaseCorrelationParams& params = {}
    );
};

// Functional convenience wrapper
[[nodiscard]] inline PhaseCorrelationResult phase_correlate(
    const float* a,
    const float* b,
    int32_t width,
    int32_t height,
    const PhaseCorrelationParams& params = {}
) {
    return PhaseCorrelator::estimate(a, b, width, height, params);
}

} // namespace stv::cv
