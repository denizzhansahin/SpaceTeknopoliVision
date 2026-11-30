// core_cpp/include/stv/imaging/color_convert.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <algorithm>

namespace stv::imaging {

enum class ColorStandard {
    kBT601 = 0, // SD / Standart Kamera
    kBT709,     // 1080p Full HD
    kBT2020     // 4K / 8K UHD
};

struct ColorMatrixCoeffs {
    float c_rv;
    float c_gu;
    float c_gv;
    float c_bu;

    int32_t q_rv;
    int32_t q_gu;
    int32_t q_gv;
    int32_t q_bu;
};

// Renk standartlarına göre katsayı tablosu
inline ColorMatrixCoeffs get_color_coeffs(ColorStandard std) noexcept {
    ColorMatrixCoeffs c{};
    switch (std) {
        case ColorStandard::kBT709:
            c.c_rv = 1.5748f;   c.c_gu = 0.187324f; c.c_gv = 0.468124f; c.c_bu = 1.8556f;
            break;
        case ColorStandard::kBT2020:
            c.c_rv = 1.4746f;   c.c_gu = 0.164553f; c.c_gv = 0.571353f; c.c_bu = 1.8814f;
            break;
        case ColorStandard::kBT601:
        default:
            c.c_rv = 1.4020f;   c.c_gu = 0.344136f; c.c_gv = 0.714136f; c.c_bu = 1.7720f;
            break;
    }
    // Q10 Sabit Nokta katsayıları (1024 ile çarpılmış)
    c.q_rv = static_cast<int32_t>(c.c_rv * 1024.0f + 0.5f);
    c.q_gu = static_cast<int32_t>(c.c_gu * 1024.0f + 0.5f);
    c.q_gv = static_cast<int32_t>(c.c_gv * 1024.0f + 0.5f);
    c.q_bu = static_cast<int32_t>(c.c_bu * 1024.0f + 0.5f);
    return c;
}

// Tek piksel Q10 Sabit Noktalı YUV -> RGB Dönüşümü (Full Range)
inline void yuv_to_rgb_pixel_q10(
    uint8_t y, uint8_t u, uint8_t v,
    uint8_t& r, uint8_t& g, uint8_t& b,
    const ColorMatrixCoeffs& coeffs
) noexcept {
    const int32_t c_u = static_cast<int32_t>(u) - 128;
    const int32_t c_v = static_cast<int32_t>(v) - 128;
    const int32_t y_1024 = static_cast<int32_t>(y) * 1024 + 512;

    const int32_t r_val = (y_1024 + coeffs.q_rv * c_v) >> 10;
    const int32_t g_val = (y_1024 - coeffs.q_gu * c_u - coeffs.q_gv * c_v) >> 10;
    const int32_t b_val = (y_1024 + coeffs.q_bu * c_u) >> 10;

    r = static_cast<uint8_t>(std::clamp(r_val, 0, 255));
    g = static_cast<uint8_t>(std::clamp(g_val, 0, 255));
    b = static_cast<uint8_t>(std::clamp(b_val, 0, 255));
}

// NV12 (Y düzlemi + UV aralıklı düzlem) -> RGB dönüşümü
void convert_nv12_to_rgb(
    const uint8_t* nv12_src,
    uint8_t* rgb_dst,
    int32_t width,
    int32_t height,
    ColorStandard standard = ColorStandard::kBT709,
    bool to_bgr = false
) noexcept;

// YUV420p (3 ayrı düzlem Y, U, V) -> RGB dönüşümü
void convert_yuv420p_to_rgb(
    const uint8_t* y_plane,
    const uint8_t* u_plane,
    const uint8_t* v_plane,
    uint8_t* rgb_dst,
    int32_t width,
    int32_t height,
    int32_t y_stride,
    int32_t uv_stride,
    ColorStandard standard = ColorStandard::kBT709,
    bool to_bgr = false
) noexcept;

} // namespace stv::imaging
