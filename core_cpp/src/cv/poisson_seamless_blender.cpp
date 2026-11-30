#include "stv/cv/poisson_seamless_blender.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace stv::cv {

void blend_poisson_seamless(
    const uint8_t* src, int32_t sw, int32_t sh,
    const uint8_t* mask,
    const uint8_t* dst, int32_t dw, int32_t dh,
    uint8_t* out,
    int32_t offset_x, int32_t offset_y,
    int32_t channels,
    BlendMode mode,
    int32_t max_iters,
    float omega
) {
    if (!src || !mask || !dst || !out || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
        return;
    }
    if (channels != 1 && channels != 3) {
        return;
    }

    // Copy destination image into out buffer
    const size_t total_canvas_bytes = static_cast<size_t>(dw) * dh * channels;
    std::memcpy(out, dst, total_canvas_bytes);

    // Compute destination overlapping bounding box
    const int32_t x_min = std::max(1, offset_x);
    const int32_t x_max = std::min(dw - 2, offset_x + sw - 1);
    const int32_t y_min = std::max(1, offset_y);
    const int32_t y_max = std::min(dh - 2, offset_y + sh - 1);

    if (x_min > x_max || y_min > y_max) {
        return;
    }

    // 1. Identify Omega mask domain
    std::vector<uint8_t> in_omega(static_cast<size_t>(dw) * dh, 0);
    size_t omega_count = 0;

    for (int32_t y = y_min; y <= y_max; ++y) {
        const int32_t sy = y - offset_y;
        for (int32_t x = x_min; x <= x_max; ++x) {
            const int32_t sx = x - offset_x;
            if (sx >= 0 && sx < sw && sy >= 0 && sy < sh && mask[sy * sw + sx] > 128) {
                in_omega[y * dw + x] = 1;
                omega_count++;
            }
        }
    }

    if (omega_count == 0) {
        return;
    }

    // 2. Allocate solution field f and divergence div_v
    std::vector<float> f(total_canvas_bytes);
    std::vector<float> div_v(total_canvas_bytes, 0.0f);

    // Initialize with destination values (provides Dirichlet boundary conditions)
    for (size_t i = 0; i < total_canvas_bytes; ++i) {
        f[i] = static_cast<float>(dst[i]);
    }

    // Warm start interior region with source pixel intensities
    for (int32_t y = y_min; y <= y_max; ++y) {
        const int32_t sy = y - offset_y;
        for (int32_t x = x_min; x <= x_max; ++x) {
            if (in_omega[y * dw + x]) {
                const int32_t sx = x - offset_x;
                const int32_t dst_idx = (y * dw + x) * channels;
                const int32_t src_idx = (sy * sw + sx) * channels;
                for (int32_t c = 0; c < channels; ++c) {
                    f[dst_idx + c] = static_cast<float>(src[src_idx + c]);
                }
            }
        }
    }

    // 3. Compute discrete divergence field div(v)
    const int32_t dx[4] = {1, -1, 0, 0};
    const int32_t dy[4] = {0, 0, 1, -1};

    for (int32_t y = y_min; y <= y_max; ++y) {
        const int32_t sy = y - offset_y;
        for (int32_t x = x_min; x <= x_max; ++x) {
            if (!in_omega[y * dw + x]) continue;

            const int32_t sx = x - offset_x;
            const int32_t dst_idx = (y * dw + x) * channels;
            const int32_t src_idx = (sy * sw + sx) * channels;

            for (int32_t k = 0; k < 4; ++k) {
                const int32_t nx = x + dx[k];
                const int32_t ny = y + dy[k];
                const int32_t snx = std::clamp(sx + dx[k], 0, sw - 1);
                const int32_t sny = std::clamp(sy + dy[k], 0, sh - 1);

                const int32_t n_dst_idx = (ny * dw + nx) * channels;
                const int32_t n_src_idx = (sny * sw + snx) * channels;

                for (int32_t c = 0; c < channels; ++c) {
                    const float grad_s = static_cast<float>(src[n_src_idx + c]) - static_cast<float>(src[src_idx + c]);

                    if (mode == BlendMode::MIXED) {
                        const float grad_d = static_cast<float>(dst[n_dst_idx + c]) - static_cast<float>(dst[dst_idx + c]);
                        const float v_val = (std::abs(grad_s) > std::abs(grad_d)) ? grad_s : grad_d;
                        div_v[dst_idx + c] += v_val;
                    } else {
                        div_v[dst_idx + c] += grad_s;
                    }
                }
            }
        }
    }

    // 4. Red-Black Successive Over-Relaxation (SOR) Iterations
    for (int32_t iter = 0; iter < max_iters; ++iter) {
        // Red pass: (x + y) % 2 == 0
        for (int32_t y = y_min; y <= y_max; ++y) {
            for (int32_t x = x_min; x <= x_max; ++x) {
                if (!in_omega[y * dw + x] || ((x + y) & 1) != 0) continue;

                const int32_t idx = (y * dw + x) * channels;
                for (int32_t c = 0; c < channels; ++c) {
                    const float sum_neighbors =
                        f[((y) * dw + (x + 1)) * channels + c] +
                        f[((y) * dw + (x - 1)) * channels + c] +
                        f[((y + 1) * dw + (x)) * channels + c] +
                        f[((y - 1) * dw + (x)) * channels + c];

                    const float rhs = div_v[idx + c];
                    const float f_star = 0.25f * (sum_neighbors - rhs);
                    f[idx + c] = (1.0f - omega) * f[idx + c] + omega * f_star;
                }
            }
        }

        // Black pass: (x + y) % 2 == 1
        for (int32_t y = y_min; y <= y_max; ++y) {
            for (int32_t x = x_min; x <= x_max; ++x) {
                if (!in_omega[y * dw + x] || ((x + y) & 1) == 0) continue;

                const int32_t idx = (y * dw + x) * channels;
                for (int32_t c = 0; c < channels; ++c) {
                    const float sum_neighbors =
                        f[((y) * dw + (x + 1)) * channels + c] +
                        f[((y) * dw + (x - 1)) * channels + c] +
                        f[((y + 1) * dw + (x)) * channels + c] +
                        f[((y - 1) * dw + (x)) * channels + c];

                    const float rhs = div_v[idx + c];
                    const float f_star = 0.25f * (sum_neighbors - rhs);
                    f[idx + c] = (1.0f - omega) * f[idx + c] + omega * f_star;
                }
            }
        }
    }

    // 5. Transfer converged solutions back to output canvas
    for (int32_t y = y_min; y <= y_max; ++y) {
        for (int32_t x = x_min; x <= x_max; ++x) {
            if (in_omega[y * dw + x]) {
                const int32_t idx = (y * dw + x) * channels;
                for (int32_t c = 0; c < channels; ++c) {
                    const float val = std::round(f[idx + c]);
                    out[idx + c] = static_cast<uint8_t>(std::clamp(val, 0.0f, 255.0f));
                }
            }
        }
    }
}

} // namespace stv::cv
