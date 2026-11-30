#include "stv/cv/structure_tensor_corners.hpp"

#include <cmath>
#include <vector>
#include <algorithm>

namespace stv::cv {

std::vector<KeyPoint2f> detect_subpixel_corners_shitomasi(
    const uint8_t* src, int32_t w, int32_t h,
    int32_t max_corners, float quality_level, float min_distance
) {
    std::vector<KeyPoint2f> keypoints;
    if (!src || w <= 4 || h <= 4) return keypoints;

    const int32_t total = w * h;
    std::vector<float> gx(total, 0.0f);
    std::vector<float> gy(total, 0.0f);

    // Compute Sobel 3x3 gradients
    for (int32_t y = 1; y < h - 1; ++y) {
        for (int32_t x = 1; x < w - 1; ++x) {
            float val_gx = (static_cast<float>(src[(y - 1) * w + (x + 1)]) - static_cast<float>(src[(y - 1) * w + (x - 1)])) +
                           2.0f * (static_cast<float>(src[y * w + (x + 1)]) - static_cast<float>(src[y * w + (x - 1)])) +
                           (static_cast<float>(src[(y + 1) * w + (x + 1)]) - static_cast<float>(src[(y + 1) * w + (x - 1)]));

            float val_gy = (static_cast<float>(src[(y + 1) * w + (x - 1)]) - static_cast<float>(src[(y - 1) * w + (x - 1)])) +
                           2.0f * (static_cast<float>(src[(y + 1) * w + x]) - static_cast<float>(src[(y - 1) * w + x])) +
                           (static_cast<float>(src[(y + 1) * w + (x + 1)]) - static_cast<float>(src[(y - 1) * w + (x + 1)]));

            gx[y * w + x] = val_gx / 8.0f;
            gy[y * w + x] = val_gy / 8.0f;
        }
    }

    // Structure tensor components in 3x3 window:
    // A = sum(gx^2), B = sum(gy^2), C = sum(gx*gy)
    std::vector<float> response(total, 0.0f);
    float max_resp = 0.0f;

    for (int32_t y = 2; y < h - 2; ++y) {
        for (int32_t x = 2; x < w - 2; ++x) {
            float A = 0.0f, B = 0.0f, C = 0.0f;
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    float vx = gx[(y + dy) * w + (x + dx)];
                    float vy = gy[(y + dy) * w + (x + dx)];
                    A += vx * vx;
                    B += vy * vy;
                    C += vx * vy;
                }
            }

            // Shi-Tomasi minimum eigenvalue: lambda_min = 0.5 * ((A+B) - sqrt((A-B)^2 + 4C^2))
            float trace = A + B;
            float discr = std::sqrt(std::max(0.0f, (A - B) * (A - B) + 4.0f * C * C));
            float lambda_min = (trace - discr) * 0.5f;

            response[y * w + x] = lambda_min;
            if (lambda_min > max_resp) {
                max_resp = lambda_min;
            }
        }
    }

    if (max_resp <= 1e-6f) return keypoints;

    const float thresh = max_resp * quality_level;

    // Local peak candidates
    struct Candidate {
        int32_t x;
        int32_t y;
        float val;
    };
    std::vector<Candidate> candidates;

    for (int32_t y = 2; y < h - 2; ++y) {
        for (int32_t x = 2; x < w - 2; ++x) {
            float val = response[y * w + x];
            if (val < thresh) continue;

            // 3x3 local maximum
            bool is_max = true;
            for (int32_t dy = -1; dy <= 1 && is_max; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (response[(y + dy) * w + (x + dx)] > val) {
                        is_max = false;
                        break;
                    }
                }
            }

            if (is_max) {
                candidates.push_back({x, y, val});
            }
        }
    }

    // Sort by response descending
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.val > b.val;
    });

    const float min_dist_sq = min_distance * min_distance;

    for (const auto& cand : candidates) {
        if (static_cast<int32_t>(keypoints.size()) >= max_corners) break;

        // Check distance against accepted keypoints
        bool too_close = false;
        for (const auto& kp : keypoints) {
            float d2 = (static_cast<float>(cand.x) - kp.x) * (static_cast<float>(cand.x) - kp.x) +
                       (static_cast<float>(cand.y) - kp.y) * (static_cast<float>(cand.y) - kp.y);
            if (d2 < min_dist_sq) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;

        // 2D Taylor-Hessian sub-pixel refinement
        int32_t x = cand.x;
        int32_t y = cand.y;

        float R_c  = response[y * w + x];
        float R_l  = response[y * w + (x - 1)];
        float R_r  = response[y * w + (x + 1)];
        float R_t  = response[(y - 1) * w + x];
        float R_b  = response[(y + 1) * w + x];
        float R_tl = response[(y - 1) * w + (x - 1)];
        float R_tr = response[(y - 1) * w + (x + 1)];
        float R_bl = response[(y + 1) * w + (x - 1)];
        float R_br = response[(y + 1) * w + (x + 1)];

        float g_x = (R_r - R_l) * 0.5f;
        float g_y = (R_b - R_t) * 0.5f;

        float H_xx = R_r - 2.0f * R_c + R_l;
        float H_yy = R_b - 2.0f * R_c + R_t;
        float H_xy = (R_br - R_bl - R_tr + R_tl) * 0.25f;

        float det_H = H_xx * H_yy - H_xy * H_xy;
        float delta_x = 0.0f;
        float delta_y = 0.0f;

        if (std::abs(det_H) > 1e-6f) {
            delta_x = -(H_yy * g_x - H_xy * g_y) / det_H;
            delta_y = -(H_xx * g_y - H_xy * g_x) / det_H;
            delta_x = std::clamp(delta_x, -0.5f, 0.5f);
            delta_y = std::clamp(delta_y, -0.5f, 0.5f);
        }

        KeyPoint2f kp;
        kp.x = static_cast<float>(x) + delta_x;
        kp.y = static_cast<float>(y) + delta_y;
        kp.response = cand.val;
        keypoints.push_back(kp);
    }

    return keypoints;
}

} // namespace stv::cv
