#include "stv/cv/distance_transform_edt.hpp"

#include <cmath>
#include <vector>
#include <algorithm>

namespace stv::cv {

namespace {

constexpr float INF_VAL = 1e8f;

// 1D Felzenszwalb-Huttenlocher Distance Transform (squared distance)
void dt_1d(const float* f, float* d, int32_t n, std::vector<int32_t>& v, std::vector<float>& z) {
    int32_t k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = +1e20f;

    for (int32_t q = 1; q < n; ++q) {
        float f_q = f[q];
        float s = ((f_q + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
                  (2.0f * static_cast<float>(q - v[k]));

        while (s <= z[k]) {
            k--;
            s = ((f_q + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
                (2.0f * static_cast<float>(q - v[k]));
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = +1e20f;
    }

    k = 0;
    for (int32_t q = 0; q < n; ++q) {
        while (z[k + 1] < static_cast<float>(q)) {
            k++;
        }
        float diff = static_cast<float>(q - v[k]);
        d[q] = diff * diff + f[v[k]];
    }
}

} // namespace

void compute_exact_edt_2d(
    const uint8_t* binary_mask, float* dist_out, int32_t w, int32_t h
) noexcept {
    if (!binary_mask || !dist_out || w <= 0 || h <= 0) return;

    // Buffer for intermediate column-wise squared distances
    std::vector<float> col_sq(w * h, 0.0f);

    // Scratch buffers for 1D DT
    int32_t max_dim = std::max(w, h);
    std::vector<int32_t> v(max_dim);
    std::vector<float> z(max_dim + 1);
    std::vector<float> f_scratch(max_dim);
    std::vector<float> d_scratch(max_dim);

    // Step 1: Transform along each column
    for (int32_t x = 0; x < w; ++x) {
        for (int32_t y = 0; y < h; ++y) {
            f_scratch[y] = (binary_mask[y * w + x] == 0) ? 0.0f : INF_VAL;
        }
        dt_1d(f_scratch.data(), d_scratch.data(), h, v, z);
        for (int32_t y = 0; y < h; ++y) {
            col_sq[y * w + x] = d_scratch[y];
        }
    }

    // Step 2: Transform along each row
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            f_scratch[x] = col_sq[y * w + x];
        }
        dt_1d(f_scratch.data(), d_scratch.data(), w, v, z);
        for (int32_t x = 0; x < w; ++x) {
            float sq_d = d_scratch[x];
            dist_out[y * w + x] = std::sqrt(sq_d);
        }
    }
}

std::vector<std::pair<int32_t, int32_t>> extract_watershed_seeds(
    const float* dist_map, int32_t w, int32_t h,
    float min_dist, float min_peak_val
) {
    std::vector<std::pair<int32_t, int32_t>> seeds;
    if (!dist_map || w <= 2 || h <= 2) return seeds;

    const float min_dist_sq = min_dist * min_dist;

    for (int32_t y = 1; y < h - 1; ++y) {
        for (int32_t x = 1; x < w - 1; ++x) {
            float val = dist_map[y * w + x];
            if (val < min_peak_val) continue;

            // Check 8-neighborhood local maximum
            bool is_max = true;
            for (int32_t dy = -1; dy <= 1 && is_max; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (dist_map[(y + dy) * w + (x + dx)] > val) {
                        is_max = false;
                        break;
                    }
                }
            }

            if (is_max) {
                // Check distance against already detected seeds
                bool too_close = false;
                for (const auto& [sx, sy] : seeds) {
                    float d2 = static_cast<float>((x - sx) * (x - sx) + (y - sy) * (y - sy));
                    if (d2 < min_dist_sq) {
                        too_close = true;
                        break;
                    }
                }
                if (!too_close) {
                    seeds.emplace_back(x, y);
                }
            }
        }
    }

    return seeds;
}

} // namespace stv::cv
