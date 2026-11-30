#pragma once

#include <cstdint>
#include <vector>

namespace stv::cv {

/**
 * Camera Intrinsic Parameters and Brown-Conrady Distortion Model:
 * fx, fy: Focal lengths in pixels.
 * cx, cy: Principal point coordinates in pixels.
 * k1, k2, k3: Radial distortion coefficients.
 * p1, p2: Tangential (decentering) distortion coefficients.
 */
struct CameraIntrinsics {
    float fx{1.0f};
    float fy{1.0f};
    float cx{0.0f};
    float cy{0.0f};
    float k1{0.0f};
    float k2{0.0f};
    float p1{0.0f};
    float p2{0.0f};
    float k3{0.0f};
};

/**
 * Precomputed Q16.16 Fixed-Point Remapping Lookup Table:
 * High 16-bits: Integer coordinate index (x0, y0).
 * Low 16-bits: Sub-pixel fractional weight [0, 65535].
 */
struct UndistortMapQ16 {
    int32_t width{0};
    int32_t height{0};
    std::vector<int32_t> map_x_q16;
    std::vector<int32_t> map_y_q16;
};

/**
 * Generates Q16.16 lookup table for fast lens undistortion.
 */
UndistortMapQ16 build_undistort_lut_q16(int32_t w, int32_t h, const CameraIntrinsics& intr);

/**
 * Remaps an image using precomputed Q16.16 fixed-point lookup table.
 * channels: 1 (grayscale) or 3 (interleaved RGB/BGR).
 */
void remap_bilinear_q16_simd(
    const uint8_t* src, int32_t src_w, int32_t src_h,
    uint8_t* dst, int32_t dst_w, int32_t dst_h,
    const UndistortMapQ16& lut, int32_t channels = 1, uint8_t border_val = 0
) noexcept;

/**
 * Single-call full image undistortion routine.
 */
void undistort_image(
    const uint8_t* src, int32_t w, int32_t h,
    uint8_t* dst, const CameraIntrinsics& intr, int32_t channels = 1
);

} // namespace stv::cv
