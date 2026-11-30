#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

struct HoughLine {
    float rho{0.0f};
    float theta{0.0f}; // In radians [0, pi)
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};
    float score{0.0f};
};

struct HoughCircle {
    float cx{0.0f};
    float cy{0.0f};
    float radius{0.0f};
    float score{0.0f};
};

/**
 * Gradient-Guided Radon-Hough Line Detector:
 * O(1) voting along local Scharr/Sobel gradient angles theta +/- delta_theta.
 * Uses polar Hesse normal form rho = x*cos(theta) + y*sin(theta).
 *
 * edges: (H, W) uint8 binary edge map from Canny.
 * gx, gy: (H, W) int16 gradient buffers.
 * w, h: image width and height.
 * rho_res: distance resolution in pixels (default: 1.0f).
 * theta_res_deg: angular resolution in degrees (default: 1.0f).
 * threshold: minimum accumulator votes for line detection.
 * min_line_len: minimum length of extracted line segments in pixels.
 * max_line_gap: maximum allowed gap between points on the same line.
 */
std::vector<HoughLine> detect_hough_lines(
    const uint8_t* edges, const int16_t* gx, const int16_t* gy,
    int32_t w, int32_t h, float rho_res = 1.0f, float theta_res_deg = 1.0f,
    int32_t threshold = 40, float min_line_len = 20.0f, float max_line_gap = 10.0f
);

/**
 * Gradient-Guided Radon-Hough Circle Detector:
 * Votes along gradient normal lines (x +/- r*Gx/M, y +/- r*Gy/M).
 * Accumulates center votes, suppresses local non-maxima, and extracts dominant radius.
 */
std::vector<HoughCircle> detect_hough_circles(
    const uint8_t* edges, const int16_t* gx, const int16_t* gy,
    int32_t w, int32_t h, float min_radius = 5.0f, float max_radius = 80.0f,
    int32_t threshold = 25
);

} // namespace stv::cv
