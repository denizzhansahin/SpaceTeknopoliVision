#include "stv/cv/dct_engine.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace stv::cv {

namespace {
constexpr float PI_F = 3.14159265358979323846f;
}

std::vector<float> DctEngine::compute_dct_basis(int32_t n, bool orthonormal) {
    if (n <= 0) return {};
    std::vector<float> basis(static_cast<size_t>(n) * n);

    const float a0 = orthonormal ? std::sqrt(1.0f / static_cast<float>(n)) : 1.0f;
    const float ak = orthonormal ? std::sqrt(2.0f / static_cast<float>(n)) : 1.0f;

    for (int32_t k = 0; k < n; ++k) {
        const float alpha = (k == 0) ? a0 : ak;
        for (int32_t i = 0; i < n; ++i) {
            const float angle = (PI_F * static_cast<float>(2 * i + 1) * static_cast<float>(k)) /
                                static_cast<float>(2 * n);
            basis[static_cast<size_t>(k) * n + i] = alpha * std::cos(angle);
        }
    }
    return basis;
}

void DctEngine::dct_2d(
    const float* src,
    float* dst,
    int32_t width,
    int32_t height,
    bool orthonormal
) {
    if (!src || !dst || width <= 0 || height <= 0) return;

    const std::vector<float> basis_w = compute_dct_basis(width, orthonormal);
    const std::vector<float> basis_h = (width == height) ? basis_w : compute_dct_basis(height, orthonormal);

    // Intermediate buffer for row transforms: H x W
    std::vector<float> temp(static_cast<size_t>(height) * width);

    // Step 1: 1D DCT along rows: temp = src * C_w^T
    for (int32_t y = 0; y < height; ++y) {
        const float* row_in = src + (static_cast<size_t>(y) * width);
        float* row_temp = temp.data() + (static_cast<size_t>(y) * width);

        for (int32_t u = 0; u < width; ++u) {
            const float* c_row = basis_w.data() + (static_cast<size_t>(u) * width);
            float sum = 0.0f;
            for (int32_t x = 0; x < width; ++x) {
                sum += row_in[x] * c_row[x];
            }
            row_temp[u] = sum;
        }
    }

    // Step 2: 1D DCT along columns: dst = C_h * temp
    for (int32_t u = 0; u < width; ++u) {
        for (int32_t v = 0; v < height; ++v) {
            const float* c_row = basis_h.data() + (static_cast<size_t>(v) * height);
            float sum = 0.0f;
            for (int32_t y = 0; y < height; ++y) {
                sum += c_row[y] * temp[static_cast<size_t>(y) * width + u];
            }
            dst[static_cast<size_t>(v) * width + u] = sum;
        }
    }
}

void DctEngine::idct_2d(
    const float* src,
    float* dst,
    int32_t width,
    int32_t height,
    bool orthonormal
) {
    if (!src || !dst || width <= 0 || height <= 0) return;

    const std::vector<float> basis_w = compute_dct_basis(width, orthonormal);
    const std::vector<float> basis_h = (width == height) ? basis_w : compute_dct_basis(height, orthonormal);

    std::vector<float> temp(static_cast<size_t>(height) * width);

    // Step 1: 1D IDCT along columns: temp = C_h^T * src
    for (int32_t u = 0; u < width; ++u) {
        for (int32_t y = 0; y < height; ++y) {
            float sum = 0.0f;
            for (int32_t v = 0; v < height; ++v) {
                // Basis column element: basis_h[v * height + y]
                sum += basis_h[static_cast<size_t>(v) * height + y] * src[static_cast<size_t>(v) * width + u];
            }
            temp[static_cast<size_t>(y) * width + u] = sum;
        }
    }

    // Step 2: 1D IDCT along rows: dst = temp * C_w
    for (int32_t y = 0; y < height; ++y) {
        const float* row_temp = temp.data() + (static_cast<size_t>(y) * width);
        float* row_out = dst + (static_cast<size_t>(y) * width);

        for (int32_t x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int32_t u = 0; u < width; ++u) {
                // Basis column element: basis_w[u * width + x]
                sum += row_temp[u] * basis_w[static_cast<size_t>(u) * width + x];
            }
            row_out[x] = sum;
        }
    }
}

void DctEngine::block_dct_2d(
    const float* src,
    float* dst,
    int32_t width,
    int32_t height,
    int32_t block_size,
    bool orthonormal
) {
    if (!src || !dst || width <= 0 || height <= 0 || block_size <= 0) return;

    const std::vector<float> basis = compute_dct_basis(block_size, orthonormal);
    const int32_t b = block_size;
    std::vector<float> in_block(static_cast<size_t>(b) * b);
    std::vector<float> out_block(static_cast<size_t>(b) * b);
    std::vector<float> temp(static_cast<size_t>(b) * b);

    for (int32_t by = 0; by < height; by += b) {
        const int32_t cur_h = std::min(b, height - by);
        for (int32_t bx = 0; bx < width; bx += b) {
            const int32_t cur_w = std::min(b, width - bx);

            if (cur_w == b && cur_h == b) {
                // Extract full block
                for (int32_t y = 0; y < b; ++y) {
                    for (int32_t x = 0; x < b; ++x) {
                        in_block[y * b + x] = src[(by + y) * width + (bx + x)];
                    }
                }

                // Row transform: temp = in_block * C^T
                for (int32_t y = 0; y < b; ++y) {
                    for (int32_t u = 0; u < b; ++u) {
                        float sum = 0.0f;
                        for (int32_t x = 0; x < b; ++x) {
                            sum += in_block[y * b + x] * basis[u * b + x];
                        }
                        temp[y * b + u] = sum;
                    }
                }

                // Col transform: out_block = C * temp
                for (int32_t u = 0; u < b; ++u) {
                    for (int32_t v = 0; v < b; ++v) {
                        float sum = 0.0f;
                        for (int32_t y = 0; y < b; ++y) {
                            sum += basis[v * b + y] * temp[y * b + u];
                        }
                        dst[(by + v) * width + (bx + u)] = sum;
                    }
                }
            } else {
                // Border block: copy unpadded
                for (int32_t y = 0; y < cur_h; ++y) {
                    for (int32_t x = 0; x < cur_w; ++x) {
                        dst[(by + y) * width + (bx + x)] = src[(by + y) * width + (bx + x)];
                    }
                }
            }
        }
    }
}

void DctEngine::block_idct_2d(
    const float* src,
    float* dst,
    int32_t width,
    int32_t height,
    int32_t block_size,
    bool orthonormal
) {
    if (!src || !dst || width <= 0 || height <= 0 || block_size <= 0) return;

    const std::vector<float> basis = compute_dct_basis(block_size, orthonormal);
    const int32_t b = block_size;
    std::vector<float> in_block(static_cast<size_t>(b) * b);
    std::vector<float> temp(static_cast<size_t>(b) * b);

    for (int32_t by = 0; by < height; by += b) {
        const int32_t cur_h = std::min(b, height - by);
        for (int32_t bx = 0; bx < width; bx += b) {
            const int32_t cur_w = std::min(b, width - bx);

            if (cur_w == b && cur_h == b) {
                for (int32_t y = 0; y < b; ++y) {
                    for (int32_t x = 0; x < b; ++x) {
                        in_block[y * b + x] = src[(by + y) * width + (bx + x)];
                    }
                }

                // Col IDCT: temp = C^T * in_block
                for (int32_t u = 0; u < b; ++u) {
                    for (int32_t y = 0; y < b; ++y) {
                        float sum = 0.0f;
                        for (int32_t v = 0; v < b; ++v) {
                            sum += basis[v * b + y] * in_block[v * b + u];
                        }
                        temp[y * b + u] = sum;
                    }
                }

                // Row IDCT: dst = temp * C
                for (int32_t y = 0; y < b; ++y) {
                    for (int32_t x = 0; x < b; ++x) {
                        float sum = 0.0f;
                        for (int32_t u = 0; u < b; ++u) {
                            sum += temp[y * b + u] * basis[u * b + x];
                        }
                        dst[(by + y) * width + (bx + x)] = sum;
                    }
                }
            } else {
                for (int32_t y = 0; y < cur_h; ++y) {
                    for (int32_t x = 0; x < cur_w; ++x) {
                        dst[(by + y) * width + (bx + x)] = src[(by + y) * width + (bx + x)];
                    }
                }
            }
        }
    }
}

} // namespace stv::cv
