#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

struct CornerPoint {
    float x{0.0f};
    float y{0.0f};
    float response{0.0f};
};

/**
 * Canny edge detection:
 * 1. Optional 5x5 Gaussian blur
 * 2. Sobel horizontal & vertical gradients: Ix, Iy
 * 3. Gradient magnitude & direction calculation
 * 4. Non-Maximum Suppression (NMS) in 4 directions
 * 5. Hysteresis double-thresholding (low_thresh, high_thresh) with 8-connectivity edge tracking
 * Output: uint8 binary edge map (0 or 255)
 */
void canny(const float* src, uint8_t* dst, int width, int height,
           float low_thresh, float high_thresh, bool use_gaussian = true);

/**
 * Computes Harris or Štépan-Tomasi corner response map:
 * Local structure tensor M = [ A  C ]
 *                            [ C  B ]
 * Harris response: R = det(M) - k * trace(M)^2 = (AB - C^2) - k * (A + B)^2
 * Štépan-Tomasi response: R = min(lambda1, lambda2) = (A + B - sqrt((A - B)^2 + 4C^2)) / 2
 */
void corner_response(const float* src, float* response, int width, int height,
                     int block_size = 3, float k = 0.04f, bool use_stepan_tomasi = false);

/**
 * Extracts corner locations from response map with non-maximum suppression within min_distance.
 */
std::vector<CornerPoint> detect_corners(const float* response, int width, int height,
                                       float threshold, int min_distance = 5);

/**
 * Edge-preserving bilateral filter:
 * I_filtered(p) = (1 / Wp) * sum_{q in Omega} G_space(||p - q||) * G_color(|Ip - Iq|) * Iq
 */
void bilateral_filter(const float* src, float* dst, int width, int height,
                      int diameter = 5, float sigma_color = 0.1f, float sigma_space = 2.0f);

/**
 * Otsu's global binarization:
 * Finds optimal threshold t* maximizing inter-class variance sigma_B^2(t).
 * Returns the optimal threshold in float (matching src range).
 * If dst is non-null, writes binary mask (0 or 255).
 */
float otsu_threshold(const float* src, uint8_t* dst, int width, int height);

} // namespace stv::cv
