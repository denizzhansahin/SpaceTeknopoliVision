#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

enum class MorphOp {
    Erode,
    Dilate,
    Open,
    Close,
    Gradient,
    TopHat,
    BlackHat
};

enum class MorphShape {
    Rect,
    Cross,
    Ellipse
};

struct StructuringElement {
    int width{3};
    int height{3};
    int anchor_x{1};
    int anchor_y{1};
    std::vector<uint8_t> data; // 1 for active kernel pixel, 0 for inactive
};

/**
 * Creates a standard structuring element (Rect, Cross, or Ellipse).
 */
StructuringElement create_structuring_element(MorphShape shape, int ksize = 3);

/**
 * Grayscale / binary morphological erosion:
 * dst(x, y) = min_{(i, j) in B} src(x + i, y + j)
 */
void erode(const float* src, float* dst, int width, int height,
           const StructuringElement& se);

/**
 * Grayscale / binary morphological dilation:
 * dst(x, y) = max_{(i, j) in B} src(x - i, y - j)
 */
void dilate(const float* src, float* dst, int width, int height,
            const StructuringElement& se);

/**
 * Morphological composite operation:
 * Open     = Dilate(Erode(src))
 * Close    = Erode(Dilate(src))
 * Gradient = Dilate(src) - Erode(src)
 * TopHat   = src - Open(src)
 * BlackHat = Close(src) - src
 */
void morphology_ex(const float* src, float* dst, int width, int height,
                   MorphOp op, const StructuringElement& se);

/**
 * Zhang-Suen parallel thinning / skeletonization algorithm for binary masks.
 * Input src: binary uint8 (0 for background, >0 for foreground)
 * Output dst: single-pixel wide skeleton (0 for background, 255 for skeleton)
 */
void zhang_suen_thinning(const uint8_t* src, uint8_t* dst, int width, int height);

} // namespace stv::cv
