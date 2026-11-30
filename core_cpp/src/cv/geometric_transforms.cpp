#include "stv/cv/geometric_transforms.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>

namespace stv::cv {

bool invert_affine_transform(const float* M, float* M_inv) {
    if (!M || !M_inv) return false;

    float a00 = M[0], a01 = M[1], tx = M[2];
    float a10 = M[3], a11 = M[4], ty = M[5];

    float det = a00 * a11 - a01 * a10;
    if (std::abs(det) < 1e-12f) {
        return false;
    }

    float inv_det = 1.0f / det;
    float b00 =  a11 * inv_det;
    float b01 = -a01 * inv_det;
    float b10 = -a10 * inv_det;
    float b11 =  a00 * inv_det;

    M_inv[0] = b00;
    M_inv[1] = b01;
    M_inv[2] = -(b00 * tx + b01 * ty);

    M_inv[3] = b10;
    M_inv[4] = b11;
    M_inv[5] = -(b10 * tx + b11 * ty);

    return true;
}

bool invert_perspective_transform(const float* H, float* H_inv) {
    if (!H || !H_inv) return false;

    float h00 = H[0], h01 = H[1], h02 = H[2];
    float h10 = H[3], h11 = H[4], h12 = H[5];
    float h20 = H[6], h21 = H[7], h22 = H[8];

    float c00 =  (h11 * h22 - h12 * h21);
    float c01 = -(h10 * h22 - h12 * h20);
    float c02 =  (h10 * h21 - h11 * h20);

    float c10 = -(h01 * h22 - h02 * h21);
    float c11 =  (h00 * h22 - h02 * h20);
    float c12 = -(h00 * h21 - h01 * h20);

    float c20 =  (h01 * h12 - h02 * h11);
    float c21 = -(h00 * h12 - h02 * h10);
    float c22 =  (h00 * h11 - h01 * h10);

    float det = h00 * c00 + h01 * c01 + h02 * c02;
    if (std::abs(det) < 1e-12f) {
        return false;
    }

    float inv_det = 1.0f / det;
    // Transpose of cofactor matrix divided by det
    H_inv[0] = c00 * inv_det;
    H_inv[1] = c10 * inv_det;
    H_inv[2] = c20 * inv_det;

    H_inv[3] = c01 * inv_det;
    H_inv[4] = c11 * inv_det;
    H_inv[5] = c21 * inv_det;

    H_inv[6] = c02 * inv_det;
    H_inv[7] = c12 * inv_det;
    H_inv[8] = c22 * inv_det;

    return true;
}

void warp_affine(const float* src, float* dst,
                 int width, int height, int channels,
                 const float* M_2x3,
                 InterpolationMode interp,
                 float border_value) {
    if (!src || !dst || width <= 0 || height <= 0 || channels <= 0 || !M_2x3) return;

    float M_inv[6];
    if (!invert_affine_transform(M_2x3, M_inv)) {
        std::fill(dst, dst + (width * height * channels), border_value);
        return;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float src_x = M_inv[0] * static_cast<float>(x) + M_inv[1] * static_cast<float>(y) + M_inv[2];
            float src_y = M_inv[3] * static_cast<float>(x) + M_inv[4] * static_cast<float>(y) + M_inv[5];

            int dst_pixel_idx = (y * width + x) * channels;

            if (interp == InterpolationMode::Nearest) {
                int sx = static_cast<int>(std::round(src_x));
                int sy = static_cast<int>(std::round(src_y));

                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    int src_idx = (sy * width + sx) * channels;
                    for (int c = 0; c < channels; ++c) {
                        dst[dst_pixel_idx + c] = src[src_idx + c];
                    }
                } else {
                    for (int c = 0; c < channels; ++c) {
                        dst[dst_pixel_idx + c] = border_value;
                    }
                }
            } else { // Bilinear
                if (src_x < 0.0f || src_x > static_cast<float>(width - 1) ||
                    src_y < 0.0f || src_y > static_cast<float>(height - 1)) {
                    for (int c = 0; c < channels; ++c) {
                        dst[dst_pixel_idx + c] = border_value;
                    }
                    continue;
                }

                int x0 = static_cast<int>(std::floor(src_x));
                int y0 = static_cast<int>(std::floor(src_y));
                int x1 = std::min(x0 + 1, width - 1);
                int y1 = std::min(y0 + 1, height - 1);

                float dx = src_x - static_cast<float>(x0);
                float dy = src_y - static_cast<float>(y0);

                float w00 = (1.0f - dx) * (1.0f - dy);
                float w10 = dx * (1.0f - dy);
                float w01 = (1.0f - dx) * dy;
                float w11 = dx * dy;

                int idx00 = (y0 * width + x0) * channels;
                int idx10 = (y0 * width + x1) * channels;
                int idx01 = (y1 * width + x0) * channels;
                int idx11 = (y1 * width + x1) * channels;

                for (int c = 0; c < channels; ++c) {
                    dst[dst_pixel_idx + c] = w00 * src[idx00 + c] +
                                             w10 * src[idx10 + c] +
                                             w01 * src[idx01 + c] +
                                             w11 * src[idx11 + c];
                }
            }
        }
    }
}

void warp_perspective(const float* src, float* dst,
                      int width, int height, int channels,
                      const float* H_3x3,
                      InterpolationMode interp,
                      float border_value) {
    if (!src || !dst || width <= 0 || height <= 0 || channels <= 0 || !H_3x3) return;

    float H_inv[9];
    if (!invert_perspective_transform(H_3x3, H_inv)) {
        std::fill(dst, dst + (width * height * channels), border_value);
        return;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float fx = static_cast<float>(x);
            float fy = static_cast<float>(y);

            float w_proj = H_inv[6] * fx + H_inv[7] * fy + H_inv[8];
            int dst_pixel_idx = (y * width + x) * channels;

            if (std::abs(w_proj) < 1e-10f) {
                for (int c = 0; c < channels; ++c) dst[dst_pixel_idx + c] = border_value;
                continue;
            }

            float inv_w = 1.0f / w_proj;
            float src_x = (H_inv[0] * fx + H_inv[1] * fy + H_inv[2]) * inv_w;
            float src_y = (H_inv[3] * fx + H_inv[4] * fy + H_inv[5]) * inv_w;

            if (interp == InterpolationMode::Nearest) {
                int sx = static_cast<int>(std::round(src_x));
                int sy = static_cast<int>(std::round(src_y));

                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    int src_idx = (sy * width + sx) * channels;
                    for (int c = 0; c < channels; ++c) dst[dst_pixel_idx + c] = src[src_idx + c];
                } else {
                    for (int c = 0; c < channels; ++c) dst[dst_pixel_idx + c] = border_value;
                }
            } else { // Bilinear
                if (src_x < 0.0f || src_x > static_cast<float>(width - 1) ||
                    src_y < 0.0f || src_y > static_cast<float>(height - 1)) {
                    for (int c = 0; c < channels; ++c) dst[dst_pixel_idx + c] = border_value;
                    continue;
                }

                int x0 = static_cast<int>(std::floor(src_x));
                int y0 = static_cast<int>(std::floor(src_y));
                int x1 = std::min(x0 + 1, width - 1);
                int y1 = std::min(y0 + 1, height - 1);

                float dx = src_x - static_cast<float>(x0);
                float dy = src_y - static_cast<float>(y0);

                float w00 = (1.0f - dx) * (1.0f - dy);
                float w10 = dx * (1.0f - dy);
                float w01 = (1.0f - dx) * dy;
                float w11 = dx * dy;

                int idx00 = (y0 * width + x0) * channels;
                int idx10 = (y0 * width + x1) * channels;
                int idx01 = (y1 * width + x0) * channels;
                int idx11 = (y1 * width + x1) * channels;

                for (int c = 0; c < channels; ++c) {
                    dst[dst_pixel_idx + c] = w00 * src[idx00 + c] +
                                             w10 * src[idx10 + c] +
                                             w01 * src[idx01 + c] +
                                             w11 * src[idx11 + c];
                }
            }
        }
    }
}

void compute_integral_image(const float* src, float* integral, int width, int height) {
    if (!src || !integral || width <= 0 || height <= 0) return;

    int int_width = width + 1;

    std::memset(integral, 0, int_width * sizeof(float));

    for (int y = 0; y < height; ++y) {
        float row_sum = 0.0f;
        int curr_row = (y + 1) * int_width;
        int prev_row = y * int_width;

        integral[curr_row] = 0.0f; // Col 0 is 0

        for (int x = 0; x < width; ++x) {
            row_sum += src[y * width + x];
            integral[curr_row + (x + 1)] = integral[prev_row + (x + 1)] + row_sum;
        }
    }
}

float query_integral_rect(const float* integral, int width, int height,
                          int x1, int y1, int x2, int y2) {
    if (!integral || width <= 0 || height <= 0) return 0.0f;

    int cx1 = std::clamp(std::min(x1, x2), 0, width - 1);
    int cy1 = std::clamp(std::min(y1, y2), 0, height - 1);
    int cx2 = std::clamp(std::max(x1, x2), 0, width - 1);
    int cy2 = std::clamp(std::max(y1, y2), 0, height - 1);

    int int_width = width + 1;

    // SAT formula with 1-based indexing for bottom-right and 0-based for top-left
    float D = integral[(cy2 + 1) * int_width + (cx2 + 1)];
    float B = integral[cy1 * int_width + (cx2 + 1)];
    float C = integral[(cy2 + 1) * int_width + cx1];
    float A = integral[cy1 * int_width + cx1];

    return D - B - C + A;
}

} // namespace stv::cv
