#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cmath>

namespace stv::cv {

/**
 * Operational parameters for Farneback Dense Optical Flow estimation.
 */
struct FarnebackParams {
    double pyr_scale{0.5};     // Image scale (< 1.0) to build pyramids for each level (typically 0.5)
    int32_t levels{3};         // Number of pyramid layers (1: single resolution, 3: 3 levels)
    int32_t winsize{15};       // Averaging window size (odd integer, e.g. 13..21)
    int32_t iterations{3};     // Number of iterations at each pyramid level
    int32_t poly_n{5};         // Size of pixel neighborhood for polynomial expansion (5 or 7)
    double poly_sigma{1.1};    // Standard deviation for polynomial Gaussian weight (1.1 for 5, 1.5 for 7)
    int32_t flags{0};          // 0: default, 1: Gaussian spatial window
};

/**
 * Dense optical flow output field containing 2D motion vectors (u, v) and confidence scores.
 */
struct DenseFlowResult {
    std::vector<float> flow_u;     // Horizontal motion field (u) in pixels
    std::vector<float> flow_v;     // Vertical motion field (v) in pixels
    std::vector<float> confidence; // Photometric and structure confidence map [0.0, 1.0]
    int32_t width{0};
    int32_t height{0};

    [[nodiscard]] inline bool empty() const noexcept {
        return width <= 0 || height <= 0 || flow_u.empty();
    }

    [[nodiscard]] inline size_t size() const noexcept {
        return static_cast<size_t>(width) * height;
    }

    [[nodiscard]] inline Point2f at(int32_t x, int32_t y) const noexcept {
        if (x < 0 || x >= width || y < 0 || y >= height) return {0.0f, 0.0f};
        const size_t idx = static_cast<size_t>(y) * width + x;
        return {flow_u[idx], flow_v[idx]};
    }
};

/**
 * Gunnar Farneback's Dense Optical Flow Engine.
 * Fits local quadratic polynomials to image neighborhoods and calculates dense motion vectors
 * via multi-scale coarse-to-fine Gaussian pyramid refinement.
 */
class FarnebackOpticalFlow {
public:
    /**
     * Calculates dense optical flow between two single-channel 8-bit images.
     */
    static DenseFlowResult calc(
        const uint8_t* prev_img,
        const uint8_t* next_img,
        int32_t width,
        int32_t height,
        const FarnebackParams& params = FarnebackParams{}
    );

    /**
     * Arena-aware overload for real-time streaming passes.
     */
    static DenseFlowResult calc(
        ImageView<const uint8_t> prev,
        ImageView<const uint8_t> next,
        const FarnebackParams& params,
        ScratchArena& arena
    );
};

} // namespace stv::cv
