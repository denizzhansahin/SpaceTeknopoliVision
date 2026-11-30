#include "stv/cv/lens_undistort_lut.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stv::cv {

UndistortMapQ16 build_undistort_lut_q16(int32_t w, int32_t h, const CameraIntrinsics& intr) {
    UndistortMapQ16 lut;
    if (w <= 0 || h <= 0) return lut;

    lut.width = w;
    lut.height = h;
    lut.map_x_q16.resize(static_cast<size_t>(w) * h);
    lut.map_y_q16.resize(static_cast<size_t>(w) * h);

    const float ifx = (intr.fx != 0.0f) ? (1.0f / intr.fx) : 1.0f;
    const float ify = (intr.fy != 0.0f) ? (1.0f / intr.fy) : 1.0f;

    for (int32_t y = 0; y < h; ++y) {
        const float ny = (static_cast<float>(y) - intr.cy) * ify;
        const float ny2 = ny * ny;

        for (int32_t x = 0; x < w; ++x) {
            const float nx = (static_cast<float>(x) - intr.cx) * ifx;
            const float nx2 = nx * nx;
            const float r2 = nx2 + ny2;
            const float r4 = r2 * r2;
            const float r6 = r4 * r2;

            // Brown-Conrady polynomial radial distortion
            const float radial = 1.0f + intr.k1 * r2 + intr.k2 * r4 + intr.k3 * r6;

            // Tangential distortion
            const float dx = 2.0f * intr.p1 * nx * ny + intr.p2 * (r2 + 2.0f * nx2);
            const float dy = intr.p1 * (r2 + 2.0f * ny2) + 2.0f * intr.p2 * nx * ny;

            // Distorted normalized coordinates
            const float d_nx = nx * radial + dx;
            const float d_ny = ny * radial + dy;

            // Distorted sensor pixel coordinates
            const float src_x = d_nx * intr.fx + intr.cx;
            const float src_y = d_ny * intr.fy + intr.cy;

            // Convert to Q16.16 fixed point
            const int32_t qx = static_cast<int32_t>(std::round(src_x * 65536.0f));
            const int32_t qy = static_cast<int32_t>(std::round(src_y * 65536.0f));

            lut.map_x_q16[y * w + x] = qx;
            lut.map_y_q16[y * w + x] = qy;
        }
    }

    return lut;
}

void remap_bilinear_q16_simd(
    const uint8_t* src, int32_t src_w, int32_t src_h,
    uint8_t* dst, int32_t dst_w, int32_t dst_h,
    const UndistortMapQ16& lut, int32_t channels, uint8_t border_val
) noexcept {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    if (lut.width != dst_w || lut.height != dst_h) return;
    if (channels != 1 && channels != 3) return;

    for (int32_t dy = 0; dy < dst_h; ++dy) {
        const int32_t row_idx = dy * dst_w;
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            const int32_t qx = lut.map_x_q16[row_idx + dx];
            const int32_t qy = lut.map_y_q16[row_idx + dx];

            const int32_t x0 = qx >> 16;
            const int32_t y0 = qy >> 16;
            const uint32_t fx = static_cast<uint32_t>(qx & 0xFFFF);
            const uint32_t fy = static_cast<uint32_t>(qy & 0xFFFF);

            const int32_t x1 = x0 + 1;
            const int32_t y1 = y0 + 1;

            const int32_t out_idx = (row_idx + dx) * channels;

            // Strict inside check
            if (x0 >= 0 && x1 < src_w && y0 >= 0 && y1 < src_h) {
                const uint64_t w00 = static_cast<uint64_t>(65536U - fx) * (65536U - fy);
                const uint64_t w10 = static_cast<uint64_t>(fx) * (65536U - fy);
                const uint64_t w01 = static_cast<uint64_t>(65536U - fx) * fy;
                const uint64_t w11 = static_cast<uint64_t>(fx) * fy;

                if (channels == 1) {
                    const uint64_t p00 = src[y0 * src_w + x0];
                    const uint64_t p10 = src[y0 * src_w + x1];
                    const uint64_t p01 = src[y1 * src_w + x0];
                    const uint64_t p11 = src[y1 * src_w + x1];

                    const uint64_t val = (p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11 + (1ULL << 31)) >> 32;
                    dst[out_idx] = static_cast<uint8_t>(val);
                } else {
                    for (int32_t c = 0; c < 3; ++c) {
                        const uint64_t p00 = src[(y0 * src_w + x0) * 3 + c];
                        const uint64_t p10 = src[(y0 * src_w + x1) * 3 + c];
                        const uint64_t p01 = src[(y1 * src_w + x0) * 3 + c];
                        const uint64_t p11 = src[(y1 * src_w + x1) * 3 + c];

                        const uint64_t val = (p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11 + (1ULL << 31)) >> 32;
                        dst[out_idx + c] = static_cast<uint8_t>(val);
                    }
                }
            } else if (x0 >= -1 && x0 < src_w && y0 >= -1 && y0 < src_h) {
                // Partial boundary clamping fallback
                auto sample_clamped = [&](int32_t px, int32_t py, int32_t c) -> uint8_t {
                    if (px < 0 || px >= src_w || py < 0 || py >= src_h) return border_val;
                    return (channels == 1) ? src[py * src_w + px] : src[(py * src_w + px) * 3 + c];
                };

                const uint64_t w00 = static_cast<uint64_t>(65536U - fx) * (65536U - fy);
                const uint64_t w10 = static_cast<uint64_t>(fx) * (65536U - fy);
                const uint64_t w01 = static_cast<uint64_t>(65536U - fx) * fy;
                const uint64_t w11 = static_cast<uint64_t>(fx) * fy;

                for (int32_t c = 0; c < channels; ++c) {
                    const uint64_t p00 = sample_clamped(x0, y0, c);
                    const uint64_t p10 = sample_clamped(x1, y0, c);
                    const uint64_t p01 = sample_clamped(x0, y1, c);
                    const uint64_t p11 = sample_clamped(x1, y1, c);

                    const uint64_t val = (p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11 + (1ULL << 31)) >> 32;
                    dst[out_idx + c] = static_cast<uint8_t>(val);
                }
            } else {
                for (int32_t c = 0; c < channels; ++c) {
                    dst[out_idx + c] = border_val;
                }
            }
        }
    }
}

void undistort_image(
    const uint8_t* src, int32_t w, int32_t h,
    uint8_t* dst, const CameraIntrinsics& intr, int32_t channels
) {
    if (!src || !dst || w <= 0 || h <= 0) return;
    UndistortMapQ16 lut = build_undistort_lut_q16(w, h, intr);
    remap_bilinear_q16_simd(src, w, h, dst, w, h, lut, channels);
}

} // namespace stv::cv
