#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace stv::stream {

/**
 * @brief Zero-heap temporal consistency evaluator for streaming video frames.
 */
class TemporalConsistency {
public:
    /**
     * @brief Computes mean absolute photometric warping error between two consecutive frames.
     * 
     * @param curr Current frame I_t [width * height * channels].
     * @param prev Previous frame I_{t-1} [width * height * channels].
     * @param flow_u Horizontal optical flow [width * height].
     * @param flow_v Vertical optical flow [width * height].
     * @param width Frame width.
     * @param height Frame height.
     * @param channels Channel count (1 or 3).
     * @return float Normalized warping loss in [0, 255].
     */
    static float compute_photometric_warp_error(
        const uint8_t* curr,
        const uint8_t* prev,
        const float* flow_u,
        const float* flow_v,
        int32_t width,
        int32_t height,
        int32_t channels = 1
    ) noexcept {
        if (!curr || !prev || !flow_u || !flow_v || width <= 0 || height <= 0 || channels <= 0) {
            return 0.0f;
        }

        double total_err = 0.0;
        int64_t valid_pixels = 0;

        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                int32_t idx = y * width + x;
                float u = flow_u[idx];
                float v = flow_v[idx];

                // Coordinates in previous frame
                float prev_x = static_cast<float>(x) + u;
                float prev_y = static_cast<float>(y) + v;

                if (prev_x >= 0.0f && prev_x < width - 1 && prev_y >= 0.0f && prev_y < height - 1) {
                    // Bilinear sampling from previous frame
                    int32_t x0 = static_cast<int32_t>(prev_x);
                    int32_t y0 = static_cast<int32_t>(prev_y);
                    int32_t x1 = x0 + 1;
                    int32_t y1 = y0 + 1;

                    float dx = prev_x - x0;
                    float dy = prev_y - y0;

                    for (int32_t c = 0; c < channels; ++c) {
                        float p00 = prev[(y0 * width + x0) * channels + c];
                        float p10 = prev[(y0 * width + x1) * channels + c];
                        float p01 = prev[(y1 * width + x0) * channels + c];
                        float p11 = prev[(y1 * width + x1) * channels + c];

                        float val_prev = (1.0f - dx) * (1.0f - dy) * p00 +
                                         dx * (1.0f - dy) * p10 +
                                         (1.0f - dx) * dy * p01 +
                                         dx * dy * p11;

                        float val_curr = curr[(y * width + x) * channels + c];
                        total_err += std::abs(val_curr - val_prev);
                    }
                    valid_pixels++;
                }
            }
        }

        if (valid_pixels == 0) return 0.0f;
        return static_cast<float>(total_err / (static_cast<double>(valid_pixels) * channels));
    }

    /**
     * @brief Computes Intersection-over-Union (IoU) between masks of consecutive frames.
     */
    static float compute_mask_temporal_iou(
        const uint8_t* mask_prev,
        const uint8_t* mask_curr,
        int32_t total_pixels
    ) noexcept {
        if (!mask_prev || !mask_curr || total_pixels <= 0) return 1.0f;

        int64_t intersection = 0;
        int64_t union_cnt = 0;

        for (int32_t i = 0; i < total_pixels; ++i) {
            bool p = mask_prev[i] > 0;
            bool c = mask_curr[i] > 0;
            if (p && c) intersection++;
            if (p || c) union_cnt++;
        }

        if (union_cnt == 0) return 1.0f; // Both empty -> perfectly consistent
        return static_cast<float>(intersection) / static_cast<float>(union_cnt);
    }
};

} // namespace stv::stream
