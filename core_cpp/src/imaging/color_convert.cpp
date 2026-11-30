// core_cpp/src/imaging/color_convert.cpp
#include "stv/imaging/color_convert.hpp"

namespace stv::imaging {

void convert_nv12_to_rgb(
    const uint8_t* nv12_src,
    uint8_t* rgb_dst,
    int32_t width,
    int32_t height,
    ColorStandard standard,
    bool to_bgr
) noexcept {
    if (!nv12_src || !rgb_dst || width <= 0 || height <= 0) return;

    const ColorMatrixCoeffs coeffs = get_color_coeffs(standard);
    const uint8_t* y_plane = nv12_src;
    const uint8_t* uv_plane = nv12_src + static_cast<size_t>(width) * height;

    const int c_r = to_bgr ? 2 : 0;
    const int c_g = 1;
    const int c_b = to_bgr ? 0 : 2;

    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* y_row = y_plane + y * width;
        const uint8_t* uv_row = uv_plane + (y / 2) * width;
        uint8_t* dst_row = rgb_dst + y * width * 3;

        for (int32_t x = 0; x < width; ++x) {
            uint8_t y_val = y_row[x];
            int32_t uv_idx = (x / 2) * 2;
            uint8_t u_val = uv_row[uv_idx];
            uint8_t v_val = uv_row[uv_idx + 1];

            uint8_t r, g, b;
            yuv_to_rgb_pixel_q10(y_val, u_val, v_val, r, g, b, coeffs);

            dst_row[x * 3 + c_r] = r;
            dst_row[x * 3 + c_g] = g;
            dst_row[x * 3 + c_b] = b;
        }
    }
}

void convert_yuv420p_to_rgb(
    const uint8_t* y_plane,
    const uint8_t* u_plane,
    const uint8_t* v_plane,
    uint8_t* rgb_dst,
    int32_t width,
    int32_t height,
    int32_t y_stride,
    int32_t uv_stride,
    ColorStandard standard,
    bool to_bgr
) noexcept {
    if (!y_plane || !u_plane || !v_plane || !rgb_dst || width <= 0 || height <= 0) return;

    const ColorMatrixCoeffs coeffs = get_color_coeffs(standard);
    const int c_r = to_bgr ? 2 : 0;
    const int c_g = 1;
    const int c_b = to_bgr ? 0 : 2;

    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* y_row = y_plane + y * y_stride;
        const uint8_t* u_row = u_plane + (y / 2) * uv_stride;
        const uint8_t* v_row = v_plane + (y / 2) * uv_stride;
        uint8_t* dst_row = rgb_dst + y * width * 3;

        for (int32_t x = 0; x < width; ++x) {
            uint8_t y_val = y_row[x];
            uint8_t u_val = u_row[x / 2];
            uint8_t v_val = v_row[x / 2];

            uint8_t r, g, b;
            yuv_to_rgb_pixel_q10(y_val, u_val, v_val, r, g, b, coeffs);

            dst_row[x * 3 + c_r] = r;
            dst_row[x * 3 + c_g] = g;
            dst_row[x * 3 + c_b] = b;
        }
    }
}

} // namespace stv::imaging
