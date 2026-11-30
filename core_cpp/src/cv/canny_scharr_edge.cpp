#include "stv/cv/canny_scharr_edge.hpp"

#include <cmath>
#include <algorithm>
#include <vector>

namespace stv::cv {

void compute_scharr_gradients_simd(
    const uint8_t* src, int16_t* gx, int16_t* gy, float* mag,
    int32_t w, int32_t h
) noexcept {
    if (!src || !gx || !gy || !mag || w <= 2 || h <= 2) return;

    // Zero borders
    for (int32_t x = 0; x < w; ++x) {
        gx[x] = 0;
        gy[x] = 0;
        mag[x] = 0.0f;
        gx[(h - 1) * w + x] = 0;
        gy[(h - 1) * w + x] = 0;
        mag[(h - 1) * w + x] = 0.0f;
    }
    for (int32_t y = 0; y < h; ++y) {
        gx[y * w] = 0;
        gy[y * w] = 0;
        mag[y * w] = 0.0f;
        gx[y * w + (w - 1)] = 0;
        gy[y * w + (w - 1)] = 0;
        mag[y * w + (w - 1)] = 0.0f;
    }

    // Separable Scharr 3x3:
    // Kx = [3, 10, 3]^T * [-1, 0, 1]
    // Ky = [-1, 0, 1]^T * [3, 10, 3]
    for (int32_t y = 1; y < h - 1; ++y) {
        const uint8_t* row_prev = src + (y - 1) * w;
        const uint8_t* row_curr = src + y * w;
        const uint8_t* row_next = src + (y + 1) * w;

        for (int32_t x = 1; x < w - 1; ++x) {
            int32_t idx = y * w + x;

            // Horizontal gradient Gx
            // 3*(p02 - p00) + 10*(p12 - p10) + 3*(p22 - p20)
            int32_t val_gx = 3 * (static_cast<int32_t>(row_prev[x + 1]) - static_cast<int32_t>(row_prev[x - 1])) +
                             10 * (static_cast<int32_t>(row_curr[x + 1]) - static_cast<int32_t>(row_curr[x - 1])) +
                             3 * (static_cast<int32_t>(row_next[x + 1]) - static_cast<int32_t>(row_next[x - 1]));

            // Vertical gradient Gy
            // 3*(p20 - p00) + 10*(p21 - p01) + 3*(p22 - p02)
            int32_t val_gy = 3 * (static_cast<int32_t>(row_next[x - 1]) - static_cast<int32_t>(row_prev[x - 1])) +
                             10 * (static_cast<int32_t>(row_next[x]) - static_cast<int32_t>(row_prev[x])) +
                             3 * (static_cast<int32_t>(row_next[x + 1]) - static_cast<int32_t>(row_prev[x + 1]));

            gx[idx] = static_cast<int16_t>(std::clamp(val_gx, -32767, 32767));
            gy[idx] = static_cast<int16_t>(std::clamp(val_gy, -32767, 32767));
            mag[idx] = std::sqrt(static_cast<float>(val_gx * val_gx + val_gy * val_gy));
        }
    }
}

void canny_edge_detector(
    const uint8_t* src, uint8_t* edges_out, int32_t w, int32_t h,
    float low_thresh, float high_thresh, bool use_scharr
) noexcept {
    if (!src || !edges_out || w <= 2 || h <= 2) return;

    const int32_t total = w * h;
    std::fill(edges_out, edges_out + total, static_cast<uint8_t>(0));

    std::vector<int16_t> gx(total, 0);
    std::vector<int16_t> gy(total, 0);
    std::vector<float> mag(total, 0.0f);

    if (use_scharr) {
        compute_scharr_gradients_simd(src, gx.data(), gy.data(), mag.data(), w, h);
    } else {
        // Standard Sobel 3x3
        for (int32_t y = 1; y < h - 1; ++y) {
            const uint8_t* r_prev = src + (y - 1) * w;
            const uint8_t* r_curr = src + y * w;
            const uint8_t* r_next = src + (y + 1) * w;
            for (int32_t x = 1; x < w - 1; ++x) {
                int32_t idx = y * w + x;
                int32_t val_gx = (static_cast<int32_t>(r_prev[x + 1]) - static_cast<int32_t>(r_prev[x - 1])) +
                                 2 * (static_cast<int32_t>(r_curr[x + 1]) - static_cast<int32_t>(r_curr[x - 1])) +
                                 (static_cast<int32_t>(r_next[x + 1]) - static_cast<int32_t>(r_next[x - 1]));
                int32_t val_gy = (static_cast<int32_t>(r_next[x - 1]) - static_cast<int32_t>(r_prev[x - 1])) +
                                 2 * (static_cast<int32_t>(r_next[x]) - static_cast<int32_t>(r_prev[x])) +
                                 (static_cast<int32_t>(r_next[x + 1]) - static_cast<int32_t>(r_prev[x + 1]));
                gx[idx] = static_cast<int16_t>(val_gx);
                gy[idx] = static_cast<int16_t>(val_gy);
                mag[idx] = std::sqrt(static_cast<float>(val_gx * val_gx + val_gy * val_gy));
            }
        }
    }

    // Step 2: Non-Maximum Suppression (NMS) with trigonometric-free sector quantization
    // tan(22.5 deg) = 0.41421356f
    // tan(67.5 deg) = 2.41421356f
    constexpr float TAN_22_5 = 0.41421356f;
    constexpr float TAN_67_5 = 2.41421356f;

    std::vector<float> nms_mag(total, 0.0f);

    for (int32_t y = 1; y < h - 1; ++y) {
        for (int32_t x = 1; x < w - 1; ++x) {
            int32_t idx = y * w + x;
            float m = mag[idx];
            if (m < low_thresh) continue;

            float abs_gx = std::abs(static_cast<float>(gx[idx]));
            float abs_gy = std::abs(static_cast<float>(gy[idx]));

            float m1 = 0.0f, m2 = 0.0f;

            if (abs_gy < TAN_22_5 * abs_gx) {
                // 0 deg (horizontal normal, check left/right)
                m1 = mag[idx - 1];
                m2 = mag[idx + 1];
            } else if (abs_gy > TAN_67_5 * abs_gx) {
                // 90 deg (vertical normal, check top/bottom)
                m1 = mag[idx - w];
                m2 = mag[idx + w];
            } else {
                // Diagonal: 45 or 135 deg
                bool same_sign = (gx[idx] > 0 && gy[idx] > 0) || (gx[idx] < 0 && gy[idx] < 0);
                if (same_sign) {
                    // 45 deg (top-right and bottom-left)
                    m1 = mag[idx - w + 1];
                    m2 = mag[idx + w - 1];
                } else {
                    // 135 deg (top-left and bottom-right)
                    m1 = mag[idx - w - 1];
                    m2 = mag[idx + w + 1];
                }
            }

            if (m >= m1 && m >= m2) {
                nms_mag[idx] = m;
            }
        }
    }

    // Step 3: Hysteresis thresholding with non-recursive explicit stack
    // 0: background, 1: weak edge, 2: strong edge
    std::vector<uint8_t> edge_state(total, 0);
    std::vector<int32_t> stack;
    stack.reserve(total / 8);

    for (int32_t i = 0; i < total; ++i) {
        float m = nms_mag[i];
        if (m >= high_thresh) {
            edge_state[i] = 2; // Strong
            stack.push_back(i);
        } else if (m >= low_thresh) {
            edge_state[i] = 1; // Weak candidate
        }
    }

    // Edge tracking: expand strong edges along 8-connected weak neighbors
    const int32_t dx8[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int32_t dy8[8] = {-1, -1, -1,  0, 0,  1, 1, 1};

    while (!stack.empty()) {
        int32_t curr_idx = stack.back();
        stack.pop_back();

        int32_t cy = curr_idx / w;
        int32_t cx = curr_idx % w;

        for (int k = 0; k < 8; ++k) {
            int32_t nx = cx + dx8[k];
            int32_t ny = cy + dy8[k];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                int32_t n_idx = ny * w + nx;
                if (edge_state[n_idx] == 1) {
                    edge_state[n_idx] = 2; // Promoted to strong
                    stack.push_back(n_idx);
                }
            }
        }
    }

    // Step 4: Write final binary edge map
    for (int32_t i = 0; i < total; ++i) {
        edges_out[i] = (edge_state[i] == 2) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(0);
    }
}

} // namespace stv::cv
