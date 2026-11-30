#include "stv/cv/filters_and_features.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <queue>
#include <cstring>

namespace stv::cv {

namespace {

const float GAUSS_5x5[25] = {
    1.0f/273.0f,  4.0f/273.0f,  7.0f/273.0f,  4.0f/273.0f, 1.0f/273.0f,
    4.0f/273.0f, 16.0f/273.0f, 26.0f/273.0f, 16.0f/273.0f, 4.0f/273.0f,
    7.0f/273.0f, 26.0f/273.0f, 41.0f/273.0f, 26.0f/273.0f, 7.0f/273.0f,
    4.0f/273.0f, 16.0f/273.0f, 26.0f/273.0f, 16.0f/273.0f, 4.0f/273.0f,
    1.0f/273.0f,  4.0f/273.0f,  7.0f/273.0f,  4.0f/273.0f, 1.0f/273.0f
};

void apply_gaussian_5x5(const float* src, float* dst, int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = -2; ky <= 2; ++ky) {
                int sy = std::clamp(y + ky, 0, height - 1);
                for (int kx = -2; kx <= 2; ++kx) {
                    int sx = std::clamp(x + kx, 0, width - 1);
                    float w = GAUSS_5x5[(ky + 2) * 5 + (kx + 2)];
                    sum += src[sy * width + sx] * w;
                }
            }
            dst[y * width + x] = sum;
        }
    }
}

void compute_sobel_derivatives(const float* src, float* gx, float* gy, int width, int height) {
    for (int y = 0; y < height; ++y) {
        int ym1 = std::clamp(y - 1, 0, height - 1);
        int yp1 = std::clamp(y + 1, 0, height - 1);

        for (int x = 0; x < width; ++x) {
            int xm1 = std::clamp(x - 1, 0, width - 1);
            int xp1 = std::clamp(x + 1, 0, width - 1);

            float p00 = src[ym1 * width + xm1];
            float p01 = src[ym1 * width + x];
            float p02 = src[ym1 * width + xp1];

            float p10 = src[y * width + xm1];
            float p12 = src[y * width + xp1];

            float p20 = src[yp1 * width + xm1];
            float p21 = src[yp1 * width + x];
            float p22 = src[yp1 * width + xp1];

            // Sobel X: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
            gx[y * width + x] = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);

            // Sobel Y: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
            gy[y * width + x] = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);
        }
    }
}

} // anonymous namespace

void canny(const float* src, uint8_t* dst, int width, int height,
           float low_thresh, float high_thresh, bool use_gaussian) {
    if (!src || !dst || width <= 0 || height <= 0) return;

    size_t total = static_cast<size_t>(width * height);
    std::vector<float> smooth(total);
    if (use_gaussian) {
        apply_gaussian_5x5(src, smooth.data(), width, height);
    } else {
        std::memcpy(smooth.data(), src, total * sizeof(float));
    }

    std::vector<float> gx(total), gy(total);
    compute_sobel_derivatives(smooth.data(), gx.data(), gy.data(), width, height);

    std::vector<float> mag(total);
    std::vector<float> angle(total);
    for (size_t i = 0; i < total; ++i) {
        float x = gx[i];
        float y = gy[i];
        mag[i] = std::sqrt(x * x + y * y);
        float deg = std::atan2(y, x) * (180.0f / 3.14159265358979323846f);
        if (deg < 0.0f) deg += 180.0f;
        angle[i] = deg;
    }

    // Non-Maximum Suppression (NMS)
    std::vector<float> nms(total, 0.0f);
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            int idx = y * width + x;
            float m = mag[idx];
            if (m < low_thresh) continue;

            float deg = angle[idx];
            float q = 0.0f, r = 0.0f;

            if ((deg >= 0.0f && deg < 22.5f) || (deg >= 157.5f && deg <= 180.0f)) {
                // Horizontal edge -> normal is vertical
                q = mag[y * width + (x + 1)];
                r = mag[y * width + (x - 1)];
            } else if (deg >= 22.5f && deg < 67.5f) {
                // Diagonal 45
                q = mag[(y + 1) * width + (x + 1)];
                r = mag[(y - 1) * width + (x - 1)];
            } else if (deg >= 67.5f && deg < 112.5f) {
                // Vertical edge -> normal is horizontal
                q = mag[(y + 1) * width + x];
                r = mag[(y - 1) * width + x];
            } else { // 112.5 to 157.5
                // Diagonal 135
                q = mag[(y - 1) * width + (x + 1)];
                r = mag[(y + 1) * width + (x - 1)];
            }

            if (m >= q && m >= r) {
                nms[idx] = m;
            }
        }
    }

    // Hysteresis thresholding
    std::vector<uint8_t> edge_state(total, 0); // 0: none, 1: weak, 2: strong
    std::queue<std::pair<int, int>> q;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            float val = nms[idx];
            if (val >= high_thresh) {
                edge_state[idx] = 2;
                q.push({x, y});
            } else if (val >= low_thresh) {
                edge_state[idx] = 1;
            }
        }
    }

    // 8-connected flood fill from strong edges
    const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    while (!q.empty()) {
        auto [cx, cy] = q.front();
        q.pop();

        for (int d = 0; d < 8; ++d) {
            int nx = cx + dx[d];
            int ny = cy + dy[d];

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                int n_idx = ny * width + nx;
                if (edge_state[n_idx] == 1) { // Weak edge promoted
                    edge_state[n_idx] = 2;
                    q.push({nx, ny});
                }
            }
        }
    }

    for (size_t i = 0; i < total; ++i) {
        dst[i] = (edge_state[i] == 2) ? 255 : 0;
    }
}

void corner_response(const float* src, float* response, int width, int height,
                     int block_size, float k, bool use_stepan_tomasi) {
    if (!src || !response || width <= 0 || height <= 0) return;

    size_t total = static_cast<size_t>(width * height);
    std::vector<float> gx(total), gy(total);
    compute_sobel_derivatives(src, gx.data(), gy.data(), width, height);

    std::vector<float> Ixx(total), Iyy(total), Ixy(total);
    for (size_t i = 0; i < total; ++i) {
        Ixx[i] = gx[i] * gx[i];
        Iyy[i] = gy[i] * gy[i];
        Ixy[i] = gx[i] * gy[i];
    }

    int radius = block_size / 2;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float A = 0.0f; // sum Ixx
            float B = 0.0f; // sum Iyy
            float C = 0.0f; // sum Ixy

            for (int ky = -radius; ky <= radius; ++ky) {
                int sy = std::clamp(y + ky, 0, height - 1);
                for (int kx = -radius; kx <= radius; ++kx) {
                    int sx = std::clamp(x + kx, 0, width - 1);
                    int idx = sy * width + sx;
                    A += Ixx[idx];
                    B += Iyy[idx];
                    C += Ixy[idx];
                }
            }

            int out_idx = y * width + x;
            if (use_stepan_tomasi) {
                // Minimum eigenvalue of 2x2 matrix: [A, C; C, B]
                float trace = A + B;
                float diff = A - B;
                float disc = std::sqrt(std::max(0.0f, diff * diff + 4.0f * C * C));
                response[out_idx] = 0.5f * (trace - disc);
            } else {
                // Harris response: det - k * trace^2
                float det = A * B - C * C;
                float trace = A + B;
                response[out_idx] = det - k * (trace * trace);
            }
        }
    }
}

std::vector<CornerPoint> detect_corners(const float* response, int width, int height,
                                       float threshold, int min_distance) {
    std::vector<CornerPoint> corners;
    if (!response || width <= 0 || height <= 0) return corners;

    for (int y = min_distance; y < height - min_distance; ++y) {
        for (int x = min_distance; x < width - min_distance; ++x) {
            float val = response[y * width + x];
            if (val <= threshold) continue;

            bool is_max = true;
            for (int dy = -min_distance; dy <= min_distance && is_max; ++dy) {
                for (int dx = -min_distance; dx <= min_distance; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (response[(y + dy) * width + (x + dx)] > val) {
                        is_max = false;
                        break;
                    }
                }
            }

            if (is_max) {
                corners.push_back({static_cast<float>(x), static_cast<float>(y), val});
            }
        }
    }
    return corners;
}

void bilateral_filter(const float* src, float* dst, int width, int height,
                      int diameter, float sigma_color, float sigma_space) {
    if (!src || !dst || width <= 0 || height <= 0) return;

    int radius = diameter / 2;
    float two_sigma_space_sq = 2.0f * sigma_space * sigma_space;
    float two_sigma_color_sq = 2.0f * sigma_color * sigma_color;

    std::vector<float> space_weights((2 * radius + 1) * (2 * radius + 1));
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            float dist_sq = static_cast<float>(dx * dx + dy * dy);
            space_weights[(dy + radius) * (2 * radius + 1) + (dx + radius)] =
                std::exp(-dist_sq / two_sigma_space_sq);
        }
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float center_val = src[y * width + x];
            float sum_val = 0.0f;
            float sum_w = 0.0f;

            for (int dy = -radius; dy <= radius; ++dy) {
                int sy = std::clamp(y + dy, 0, height - 1);
                for (int dx = -radius; dx <= radius; ++dx) {
                    int sx = std::clamp(x + dx, 0, width - 1);

                    float neighbor_val = src[sy * width + sx];
                    float diff = center_val - neighbor_val;
                    float color_w = std::exp(-(diff * diff) / two_sigma_color_sq);
                    float space_w = space_weights[(dy + radius) * (2 * radius + 1) + (dx + radius)];

                    float w = space_w * color_w;
                    sum_val += neighbor_val * w;
                    sum_w += w;
                }
            }

            dst[y * width + x] = (sum_w > 1e-12f) ? (sum_val / sum_w) : center_val;
        }
    }
}

float otsu_threshold(const float* src, uint8_t* dst, int width, int height) {
    if (!src || width <= 0 || height <= 0) return 0.0f;

    size_t total = static_cast<size_t>(width * height);
    float min_val = src[0], max_val = src[0];
    for (size_t i = 1; i < total; ++i) {
        if (src[i] < min_val) min_val = src[i];
        if (src[i] > max_val) max_val = src[i];
    }

    if (max_val - min_val < 1e-7f) {
        if (dst) std::memset(dst, 0, total);
        return min_val;
    }

    // 256-bin histogram
    const int NUM_BINS = 256;
    float hist[NUM_BINS] = {0.0f};
    float scale = 255.0f / (max_val - min_val);

    for (size_t i = 0; i < total; ++i) {
        int bin = static_cast<int>((src[i] - min_val) * scale);
        bin = std::clamp(bin, 0, NUM_BINS - 1);
        hist[bin] += 1.0f;
    }

    float inv_total = 1.0f / static_cast<float>(total);
    for (int i = 0; i < NUM_BINS; ++i) {
        hist[i] *= inv_total;
    }

    float max_var = -1.0f;
    int best_bin_start = 0;
    int best_bin_end = 0;

    float omega0 = 0.0f;
    float sum_all = 0.0f;
    for (int i = 0; i < NUM_BINS; ++i) {
        sum_all += static_cast<float>(i) * hist[i];
    }

    float sum0 = 0.0f;
    for (int t = 0; t < NUM_BINS; ++t) {
        omega0 += hist[t];
        if (omega0 <= 0.0f) continue;
        float omega1 = 1.0f - omega0;
        if (omega1 <= 0.0f) break;

        sum0 += static_cast<float>(t) * hist[t];
        float mu0 = sum0 / omega0;
        float mu1 = (sum_all - sum0) / omega1;

        float diff = mu0 - mu1;
        float var_between = omega0 * omega1 * diff * diff;

        if (var_between > max_var + 1e-7f) {
            max_var = var_between;
            best_bin_start = t;
            best_bin_end = t;
        } else if (std::abs(var_between - max_var) <= 1e-7f) {
            best_bin_end = t;
        }
    }

    int best_bin = (best_bin_start + best_bin_end) / 2;
    float optimal_thresh = min_val + (static_cast<float>(best_bin) + 0.5f) / scale;

    if (dst) {
        for (size_t i = 0; i < total; ++i) {
            dst[i] = (src[i] >= optimal_thresh) ? 255 : 0;
        }
    }

    return optimal_thresh;
}

} // namespace stv::cv
