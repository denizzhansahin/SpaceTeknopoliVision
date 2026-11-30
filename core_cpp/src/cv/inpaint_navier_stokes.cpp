#include "stv/cv/inpaint_navier_stokes.hpp"
#include "stv/cv/inpaint_fmm.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace stv::cv {

bool NavierStokesInpainter::inpaint(
    ImageView<const uint8_t> src,
    ImageView<const uint8_t> mask,
    ImageView<uint8_t> dst,
    const NavierStokesInpaintParams& params
) {
    if (!src.data || !mask.data || !dst.data) return false;
    if (src.width <= 0 || src.height <= 0) return false;
    if (mask.width != src.width || mask.height != src.height) return false;
    if (dst.width != src.width || dst.height != src.height) return false;
    if (dst.channels != src.channels) return false;
    if (src.channels != 1 && src.channels != 3) return false;

    const int32_t width = src.width;
    const int32_t height = src.height;
    const int32_t channels = src.channels;

    // Check if mask has any holes
    bool has_holes = false;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* m_row = mask.row_ptr(y);
        for (int32_t x = 0; x < width; ++x) {
            if (m_row[x] > 0) {
                has_holes = true;
                break;
            }
        }
        if (has_holes) break;
    }

    if (!has_holes) {
        for (int32_t y = 0; y < height; ++y) {
            const uint8_t* s_row = src.row_ptr(y);
            uint8_t* d_row = dst.row_ptr(y);
            for (int32_t x = 0; x < width; ++x) {
                for (int32_t c = 0; c < channels; ++c) {
                    d_row[x * channels + c] = s_row[x * channels + c];
                }
            }
        }
        return true;
    }

    // 1. Initial field via FMM inpainting baseline
    FmmInpaintParams fmm_p;
    fmm_p.inpaint_radius = params.inpaint_radius;
    if (!FmmInpainter::inpaint(src, mask, dst, fmm_p)) {
        return false;
    }

    const int32_t iters = std::max(1, params.iterations);
    const float dt = std::clamp(params.dt, 0.001f, 0.25f);
    const float nu = std::clamp(params.nu, 0.001f, 1.0f);
    const int32_t sor_iters = std::max(1, params.sor_iterations);
    const float sor_omega = std::clamp(params.sor_omega, 1.0f, 1.95f);

    std::vector<float> img_f(width * height);
    std::vector<float> omega(width * height, 0.0f);
    std::vector<float> new_omega(width * height, 0.0f);

    auto idx = [width](int32_t x, int32_t y) { return y * width + x; };

    // Process each color channel independently
    for (int32_t c = 0; c < channels; ++c) {
        for (int32_t y = 0; y < height; ++y) {
            const uint8_t* d_row = dst.row_ptr(y);
            for (int32_t x = 0; x < width; ++x) {
                img_f[idx(x, y)] = static_cast<float>(d_row[x * channels + c]);
            }
        }

        for (int32_t iter = 0; iter < iters; ++iter) {
            // Compute vorticity w = Laplacian(I)
            for (int32_t y = 1; y < height - 1; ++y) {
                for (int32_t x = 1; x < width - 1; ++x) {
                    omega[idx(x, y)] = img_f[idx(x + 1, y)] + img_f[idx(x - 1, y)] +
                                      img_f[idx(x, y + 1)] + img_f[idx(x, y - 1)] -
                                      4.0f * img_f[idx(x, y)];
                }
            }

            // Transport and diffusion of vorticity inside mask Omega
            for (int32_t y = 1; y < height - 1; ++y) {
                const uint8_t* m_row = mask.row_ptr(y);
                for (int32_t x = 1; x < width - 1; ++x) {
                    if (m_row[x] == 0) {
                        new_omega[idx(x, y)] = omega[idx(x, y)];
                        continue;
                    }

                    // Isophote direction v = (-I_y, I_x) / |grad I|
                    const float ix = 0.5f * (img_f[idx(x + 1, y)] - img_f[idx(x - 1, y)]);
                    const float iy = 0.5f * (img_f[idx(x, y + 1)] - img_f[idx(x, y - 1)]);
                    const float grad_norm = std::sqrt(ix * ix + iy * iy) + 1e-6f;
                    const float vx = -iy / grad_norm;
                    const float vy = ix / grad_norm;

                    // Gradient of vorticity
                    const float wx = 0.5f * (omega[idx(x + 1, y)] - omega[idx(x - 1, y)]);
                    const float wy = 0.5f * (omega[idx(x, y + 1)] - omega[idx(x, y - 1)]);
                    const float adv = vx * wx + vy * wy;

                    // Diffusion of vorticity: Laplacian(omega)
                    const float diff_w = omega[idx(x + 1, y)] + omega[idx(x - 1, y)] +
                                         omega[idx(x, y + 1)] + omega[idx(x, y - 1)] -
                                         4.0f * omega[idx(x, y)];

                    new_omega[idx(x, y)] = omega[idx(x, y)] + dt * (adv + nu * diff_w);
                }
            }

            // Invert Laplacian: solve Delta(I) = new_omega inside Omega via Red-Black SOR
            for (int32_t sor = 0; sor < sor_iters; ++sor) {
                // Red pass ((x + y) % 2 == 0)
                for (int32_t y = 1; y < height - 1; ++y) {
                    const uint8_t* m_row = mask.row_ptr(y);
                    const int32_t x_start = 1 + ((y % 2 == 0) ? 1 : 0);
                    for (int32_t x = x_start; x < width - 1; x += 2) {
                        if (m_row[x] > 0) {
                            const float sum_n = img_f[idx(x + 1, y)] + img_f[idx(x - 1, y)] +
                                                img_f[idx(x, y + 1)] + img_f[idx(x, y - 1)];
                            const float i_star = 0.25f * (sum_n - new_omega[idx(x, y)]);
                            img_f[idx(x, y)] = (1.0f - sor_omega) * img_f[idx(x, y)] + sor_omega * i_star;
                        }
                    }
                }

                // Black pass ((x + y) % 2 == 1)
                for (int32_t y = 1; y < height - 1; ++y) {
                    const uint8_t* m_row = mask.row_ptr(y);
                    const int32_t x_start = 1 + ((y % 2 == 0) ? 0 : 1);
                    for (int32_t x = x_start; x < width - 1; x += 2) {
                        if (m_row[x] > 0) {
                            const float sum_n = img_f[idx(x + 1, y)] + img_f[idx(x - 1, y)] +
                                                img_f[idx(x, y + 1)] + img_f[idx(x, y - 1)];
                            const float i_star = 0.25f * (sum_n - new_omega[idx(x, y)]);
                            img_f[idx(x, y)] = (1.0f - sor_omega) * img_f[idx(x, y)] + sor_omega * i_star;
                        }
                    }
                }
            }
        }

        // Write channel back to dst
        for (int32_t y = 0; y < height; ++y) {
            const uint8_t* m_row = mask.row_ptr(y);
            const uint8_t* s_row = src.row_ptr(y);
            uint8_t* d_row = dst.row_ptr(y);
            for (int32_t x = 0; x < width; ++x) {
                if (m_row[x] > 0) {
                    d_row[x * channels + c] = static_cast<uint8_t>(
                        std::clamp(std::round(img_f[idx(x, y)]), 0.0f, 255.0f)
                    );
                } else {
                    d_row[x * channels + c] = s_row[x * channels + c];
                }
            }
        }
    }

    return true;
}

} // namespace stv::cv
