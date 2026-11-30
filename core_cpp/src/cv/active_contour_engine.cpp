#include "stv/cv/active_contour_engine.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace stv::cv {

namespace {

// Inverts an N x N matrix using Gauss-Jordan elimination with partial pivoting
bool invert_matrix(const std::vector<float>& A, size_t N, std::vector<float>& A_inv) {
    std::vector<float> aug(N * 2 * N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            aug[i * (2 * N) + j] = A[i * N + j];
        }
        aug[i * (2 * N) + (N + i)] = 1.0f;
    }

    for (size_t col = 0; col < N; ++col) {
        // Find pivot
        size_t max_row = col;
        float max_val = std::abs(aug[col * (2 * N) + col]);
        for (size_t row = col + 1; row < N; ++row) {
            const float v = std::abs(aug[row * (2 * N) + col]);
            if (v > max_val) {
                max_val = v;
                max_row = row;
            }
        }

        if (max_val < 1e-9f) {
            return false; // Singular matrix
        }

        // Swap rows
        if (max_row != col) {
            for (size_t k = 0; k < 2 * N; ++k) {
                std::swap(aug[col * (2 * N) + k], aug[max_row * (2 * N) + k]);
            }
        }

        // Scale pivot row
        const float pivot = aug[col * (2 * N) + col];
        const float inv_pivot = 1.0f / pivot;
        for (size_t k = 0; k < 2 * N; ++k) {
            aug[col * (2 * N) + k] *= inv_pivot;
        }

        // Eliminate column in other rows
        for (size_t row = 0; row < N; ++row) {
            if (row != col) {
                const float factor = aug[row * (2 * N) + col];
                if (std::abs(factor) > 1e-12f) {
                    for (size_t k = 0; k < 2 * N; ++k) {
                        aug[row * (2 * N) + k] -= factor * aug[col * (2 * N) + k];
                    }
                }
            }
        }
    }

    A_inv.resize(N * N);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            A_inv[i * N + j] = aug[i * (2 * N) + (N + j)];
        }
    }

    return true;
}

// Bilinear sampling of a 2D float field
float sample_bilinear(const float* field, int32_t width, int32_t height, float x, float y) {
    x = std::clamp(x, 0.0f, static_cast<float>(width - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(height - 1));

    const int32_t x0 = static_cast<int32_t>(x);
    const int32_t y0 = static_cast<int32_t>(y);
    const int32_t x1 = std::min(x0 + 1, width - 1);
    const int32_t y1 = std::min(y0 + 1, height - 1);

    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float v00 = field[y0 * width + x0];
    const float v10 = field[y0 * width + x1];
    const float v01 = field[y1 * width + x0];
    const float v11 = field[y1 * width + x1];

    return (1.0f - fx) * (1.0f - fy) * v00 +
           fx * (1.0f - fy) * v10 +
           (1.0f - fx) * fy * v01 +
           fx * fy * v11;
}

} // namespace

std::vector<Point2f> ActiveContourEngine::evolve(
    ImageView<const uint8_t> image,
    const Point2f* initial_contour,
    size_t count,
    const ActiveContourParams& params
) {
    if (!image.data || !initial_contour || count < 3) {
        if (initial_contour && count > 0) {
            return std::vector<Point2f>(initial_contour, initial_contour + count);
        }
        return {};
    }

    const int32_t width = image.width;
    const int32_t height = image.height;
    if (width < 3 || height < 3) {
        return std::vector<Point2f>(initial_contour, initial_contour + count);
    }

    // 1. Grayscale conversion if needed
    std::vector<float> gray(width * height);
    const int32_t channels = image.channels;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* row = image.row_ptr(y);
        for (int32_t x = 0; x < width; ++x) {
            if (channels == 1) {
                gray[y * width + x] = static_cast<float>(row[x]);
            } else {
                gray[y * width + x] = 0.299f * row[x * channels + 0] +
                                      0.587f * row[x * channels + 1] +
                                      0.114f * row[x * channels + 2];
            }
        }
    }

    // 2. Separable Gaussian smoothing to create wide attraction basin
    std::vector<float> tmp_blur(width * height, 0.0f);
    std::vector<float> blurred(width * height, 0.0f);
    const float k_weights[5] = {0.204f, 0.180f, 0.124f, 0.067f, 0.027f}; // sigma ~ 2.5

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            float sum = k_weights[0] * gray[y * width + x];
            for (int32_t r = 1; r < 5; ++r) {
                const int32_t x_prev = std::max(0, x - r);
                const int32_t x_next = std::min(width - 1, x + r);
                sum += k_weights[r] * (gray[y * width + x_prev] + gray[y * width + x_next]);
            }
            tmp_blur[y * width + x] = sum;
        }
    }
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            float sum = k_weights[0] * tmp_blur[y * width + x];
            for (int32_t r = 1; r < 5; ++r) {
                const int32_t y_prev = std::max(0, y - r);
                const int32_t y_next = std::min(height - 1, y + r);
                sum += k_weights[r] * (tmp_blur[y_prev * width + x] + tmp_blur[y_next * width + x]);
            }
            blurred[y * width + x] = sum;
        }
    }

    // Compute gradient magnitude field G
    std::vector<float> grad_mag(width * height, 0.0f);
    float max_mag = 1e-6f;
    for (int32_t y = 1; y < height - 1; ++y) {
        for (int32_t x = 1; x < width - 1; ++x) {
            const float gx = 0.5f * (blurred[y * width + (x + 1)] - blurred[y * width + (x - 1)]);
            const float gy = 0.5f * (blurred[(y + 1) * width + x] - blurred[(y - 1) * width + x]);
            const float mag = std::sqrt(gx * gx + gy * gy);
            grad_mag[y * width + x] = mag;
            if (mag > max_mag) max_mag = mag;
        }
    }

    // External edge attraction force: F_ext = grad(normalized_gradient_magnitude)
    std::vector<float> fx_field(width * height, 0.0f);
    std::vector<float> fy_field(width * height, 0.0f);
    const float inv_max_mag = 1.0f / max_mag;

    for (int32_t y = 1; y < height - 1; ++y) {
        for (int32_t x = 1; x < width - 1; ++x) {
            fx_field[y * width + x] = 0.5f * (grad_mag[y * width + (x + 1)] - grad_mag[y * width + (x - 1)]) * inv_max_mag;
            fy_field[y * width + x] = 0.5f * (grad_mag[(y + 1) * width + x] - grad_mag[(y - 1) * width + x]) * inv_max_mag;
        }
    }

    // 3. Assemble Pentadiagonal System M = A + gamma * I
    const size_t N = count;
    const float alpha = params.alpha;
    const float beta = params.beta;
    const float gamma = std::max(1e-4f, params.gamma);

    const float diag = 2.0f * alpha + 6.0f * beta + gamma;
    const float off1 = -alpha - 4.0f * beta;
    const float off2 = beta;

    std::vector<float> M(N * N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        M[i * N + i] = diag;
        if (params.closed) {
            M[i * N + ((i + 1) % N)] += off1;
            M[i * N + ((i + N - 1) % N)] += off1;
            M[i * N + ((i + 2) % N)] += off2;
            M[i * N + ((i + N - 2) % N)] += off2;
        } else {
            if (i + 1 < N) M[i * N + (i + 1)] += off1;
            if (i > 0) M[i * N + (i - 1)] += off1;
            if (i + 2 < N) M[i * N + (i + 2)] += off2;
            if (i > 1) M[i * N + (i - 2)] += off2;
        }
    }

    std::vector<float> M_inv;
    if (!invert_matrix(M, N, M_inv)) {
        return std::vector<Point2f>(initial_contour, initial_contour + count);
    }

    // 4. Iterative Semi-Implicit Evolution
    std::vector<Point2f> current(initial_contour, initial_contour + count);
    std::vector<float> rhs_x(N);
    std::vector<float> rhs_y(N);
    std::vector<float> next_x(N);
    std::vector<float> next_y(N);

    const int32_t max_iters = std::max(1, params.max_iterations);
    const float eps = std::max(1e-4f, params.convergence_eps);

    for (int32_t iter = 0; iter < max_iters; ++iter) {
        for (size_t i = 0; i < N; ++i) {
            const float force_x = sample_bilinear(fx_field.data(), width, height, current[i].x, current[i].y);
            const float force_y = sample_bilinear(fy_field.data(), width, height, current[i].x, current[i].y);

            rhs_x[i] = gamma * current[i].x + 2.0f * force_x;
            rhs_y[i] = gamma * current[i].y + 2.0f * force_y;
        }

        // Multiply next = M_inv * rhs
        for (size_t i = 0; i < N; ++i) {
            float sx = 0.0f;
            float sy = 0.0f;
            for (size_t j = 0; j < N; ++j) {
                const float m_ij = M_inv[i * N + j];
                sx += m_ij * rhs_x[j];
                sy += m_ij * rhs_y[j];
            }
            next_x[i] = std::clamp(sx, 0.0f, static_cast<float>(width - 1));
            next_y[i] = std::clamp(sy, 0.0f, static_cast<float>(height - 1));
        }

        // Convergence check
        float max_disp = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            const float dx = next_x[i] - current[i].x;
            const float dy = next_y[i] - current[i].y;
            const float disp = std::sqrt(dx * dx + dy * dy);
            if (disp > max_disp) max_disp = disp;
            current[i].x = next_x[i];
            current[i].y = next_y[i];
        }

        if (max_disp < eps) {
            break;
        }
    }

    return current;
}

} // namespace stv::cv
