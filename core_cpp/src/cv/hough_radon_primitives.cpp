#include "stv/cv/hough_radon_primitives.hpp"

#include <cmath>
#include <vector>
#include <algorithm>

namespace stv::cv {

namespace {

constexpr float PI_F = 3.14159265358979323846f;
constexpr float DEG2RAD = PI_F / 180.0f;

} // namespace

std::vector<HoughLine> detect_hough_lines(
    const uint8_t* edges, const int16_t* gx, const int16_t* gy,
    int32_t w, int32_t h, float rho_res, float theta_res_deg,
    int32_t threshold, float min_line_len, float max_line_gap
) {
    std::vector<HoughLine> lines;
    if (!edges || w <= 2 || h <= 2) return lines;

    const float rho_max = std::sqrt(static_cast<float>(w * w + h * h));
    const int32_t num_thetas = std::max(1, static_cast<int32_t>(180.0f / theta_res_deg));
    const int32_t num_rhos = std::max(1, static_cast<int32_t>(2.0f * rho_max / rho_res) + 1);
    const float rho_offset = rho_max;

    std::vector<float> cos_table(num_thetas);
    std::vector<float> sin_table(num_thetas);
    for (int32_t t = 0; t < num_thetas; ++t) {
        float rad = static_cast<float>(t) * theta_res_deg * DEG2RAD;
        cos_table[t] = std::cos(rad);
        sin_table[t] = std::sin(rad);
    }

    std::vector<int32_t> accum(num_thetas * num_rhos, 0);

    // Collect edge points and vote
    std::vector<std::pair<int32_t, int32_t>> edge_pts;
    edge_pts.reserve(w * h / 16);

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int32_t idx = y * w + x;
            if (edges[idx] == 0) continue;

            edge_pts.emplace_back(x, y);

            if (gx && gy) {
                // Gradient-guided O(1) voting
                float val_gx = static_cast<float>(gx[idx]);
                float val_gy = static_cast<float>(gy[idx]);
                float ang = std::atan2(val_gy, val_gx);
                if (ang < 0.0f) ang += PI_F;
                while (ang >= PI_F) ang -= PI_F;

                int32_t center_t = static_cast<int32_t>(ang / (theta_res_deg * DEG2RAD));
                center_t = std::clamp(center_t, 0, num_thetas - 1);

                // Vote in small neighborhood [-2, +2] degrees
                for (int32_t dt = -2; dt <= 2; ++dt) {
                    int32_t t = (center_t + dt + num_thetas) % num_thetas;
                    float rho = static_cast<float>(x) * cos_table[t] + static_cast<float>(y) * sin_table[t];
                    int32_t r_idx = static_cast<int32_t>((rho + rho_offset) / rho_res);
                    if (r_idx >= 0 && r_idx < num_rhos) {
                        accum[t * num_rhos + r_idx]++;
                    }
                }
            } else {
                // Full theta voting if gradients unavailable
                for (int32_t t = 0; t < num_thetas; ++t) {
                    float rho = static_cast<float>(x) * cos_table[t] + static_cast<float>(y) * sin_table[t];
                    int32_t r_idx = static_cast<int32_t>((rho + rho_offset) / rho_res);
                    if (r_idx >= 0 && r_idx < num_rhos) {
                        accum[t * num_rhos + r_idx]++;
                    }
                }
            }
        }
    }

    if (edge_pts.empty()) return lines;

    // Peak detection in accumulator
    struct Peak {
        int32_t t;
        int32_t r;
        int32_t votes;
    };
    std::vector<Peak> peaks;

    for (int32_t t = 1; t < num_thetas - 1; ++t) {
        for (int32_t r = 1; r < num_rhos - 1; ++r) {
            int32_t v = accum[t * num_rhos + r];
            if (v < threshold) continue;

            // 3x3 local maximum
            bool is_max = true;
            for (int32_t dt = -1; dt <= 1 && is_max; ++dt) {
                for (int32_t dr = -1; dr <= 1; ++dr) {
                    if (dt == 0 && dr == 0) continue;
                    if (accum[(t + dt) * num_rhos + (r + dr)] > v) {
                        is_max = false;
                        break;
                    }
                }
            }

            if (is_max) {
                peaks.push_back({t, r, v});
            }
        }
    }

    // Sort peaks by votes descending
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) {
        return a.votes > b.votes;
    });

    // Extract line segments for top peaks
    const size_t max_lines = 50;
    for (size_t i = 0; i < std::min(peaks.size(), max_lines); ++i) {
        const auto& pk = peaks[i];
        float theta = static_cast<float>(pk.t) * theta_res_deg * DEG2RAD;
        float rho = static_cast<float>(pk.r) * rho_res - rho_offset;
        float cos_t = cos_table[pk.t];
        float sin_t = sin_table[pk.t];

        // Line direction vector: (-sin_t, cos_t)
        float dir_x = -sin_t;
        float dir_y = cos_t;

        // Collect matching edge points
        std::vector<float> proj;
        for (const auto& [px, py] : edge_pts) {
            float dist = std::abs(static_cast<float>(px) * cos_t + static_cast<float>(py) * sin_t - rho);
            if (dist <= 1.5f) {
                float t_scalar = static_cast<float>(px) * dir_x + static_cast<float>(py) * dir_y;
                proj.push_back(t_scalar);
            }
        }

        if (proj.size() < 2) continue;
        std::sort(proj.begin(), proj.end());

        // Cluster segments
        float seg_start = proj[0];
        float seg_end = proj[0];

        for (size_t p = 1; p < proj.size(); ++p) {
            if (proj[p] - seg_end <= max_line_gap) {
                seg_end = proj[p];
            } else {
                if (seg_end - seg_start >= min_line_len) {
                    float x0 = rho * cos_t;
                    float y0 = rho * sin_t;
                    HoughLine hl;
                    hl.rho = rho;
                    hl.theta = theta;
                    hl.x1 = x0 + seg_start * dir_x;
                    hl.y1 = y0 + seg_start * dir_y;
                    hl.x2 = x0 + seg_end * dir_x;
                    hl.y2 = y0 + seg_end * dir_y;
                    hl.score = static_cast<float>(pk.votes);
                    lines.push_back(hl);
                }
                seg_start = proj[p];
                seg_end = proj[p];
            }
        }
        if (seg_end - seg_start >= min_line_len) {
            float x0 = rho * cos_t;
            float y0 = rho * sin_t;
            HoughLine hl;
            hl.rho = rho;
            hl.theta = theta;
            hl.x1 = x0 + seg_start * dir_x;
            hl.y1 = y0 + seg_start * dir_y;
            hl.x2 = x0 + seg_end * dir_x;
            hl.y2 = y0 + seg_end * dir_y;
            hl.score = static_cast<float>(pk.votes);
            lines.push_back(hl);
        }
    }

    return lines;
}

std::vector<HoughCircle> detect_hough_circles(
    const uint8_t* edges, const int16_t* gx, const int16_t* gy,
    int32_t w, int32_t h, float min_radius, float max_radius,
    int32_t threshold
) {
    std::vector<HoughCircle> circles;
    if (!edges || !gx || !gy || w <= 4 || h <= 4) return circles;

    // 2D Center Accumulator of size W x H
    std::vector<int32_t> accum(w * h, 0);
    std::vector<std::pair<int32_t, int32_t>> edge_pts;

    for (int32_t y = 1; y < h - 1; ++y) {
        for (int32_t x = 1; x < w - 1; ++x) {
            int32_t idx = y * w + x;
            if (edges[idx] == 0) continue;

            float val_gx = static_cast<float>(gx[idx]);
            float val_gy = static_cast<float>(gy[idx]);
            float mag = std::sqrt(val_gx * val_gx + val_gy * val_gy);
            if (mag < 15.0f) continue;

            edge_pts.emplace_back(x, y);

            float ux = val_gx / mag;
            float uy = val_gy / mag;

            for (float r = min_radius; r <= max_radius; r += 2.0f) {
                int32_t cx1 = static_cast<int32_t>(std::round(static_cast<float>(x) + r * ux));
                int32_t cy1 = static_cast<int32_t>(std::round(static_cast<float>(y) + r * uy));
                if (cx1 >= 0 && cx1 < w && cy1 >= 0 && cy1 < h) {
                    accum[cy1 * w + cx1]++;
                }

                int32_t cx2 = static_cast<int32_t>(std::round(static_cast<float>(x) - r * ux));
                int32_t cy2 = static_cast<int32_t>(std::round(static_cast<float>(y) - r * uy));
                if (cx2 >= 0 && cx2 < w && cy2 >= 0 && cy2 < h) {
                    accum[cy2 * w + cx2]++;
                }
            }
        }
    }

    if (edge_pts.empty()) return circles;

    // Find local maxima in center accumulator
    struct CenterCandidate {
        int32_t x;
        int32_t y;
        int32_t votes;
    };
    std::vector<CenterCandidate> candidates;

    for (int32_t y = 2; y < h - 2; ++y) {
        for (int32_t x = 2; x < w - 2; ++x) {
            int32_t v = accum[y * w + x];
            if (v < threshold) continue;

            bool is_max = true;
            for (int32_t dy = -2; dy <= 2 && is_max; ++dy) {
                for (int32_t dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (accum[(y + dy) * w + (x + dx)] > v) {
                        is_max = false;
                        break;
                    }
                }
            }

            if (is_max) {
                candidates.push_back({x, y, v});
            }
        }
    }

    // Radius determination via distance histogram
    for (const auto& cand : candidates) {
        int32_t r_bins = static_cast<int32_t>(max_radius - min_radius + 1);
        std::vector<int32_t> r_hist(r_bins, 0);

        for (const auto& [ex, ey] : edge_pts) {
            float dx = static_cast<float>(ex - cand.x);
            float dy = static_cast<float>(ey - cand.y);
            float dist = std::sqrt(dx * dx + dy * dy);
            if (dist >= min_radius && dist <= max_radius) {
                int32_t b = static_cast<int32_t>(dist - min_radius);
                if (b >= 0 && b < r_bins) {
                    r_hist[b]++;
                }
            }
        }

        auto max_it = std::max_element(r_hist.begin(), r_hist.end());
        if (max_it != r_hist.end() && *max_it >= 8) {
            float best_r = min_radius + static_cast<float>(std::distance(r_hist.begin(), max_it));
            HoughCircle hc;
            hc.cx = static_cast<float>(cand.x);
            hc.cy = static_cast<float>(cand.y);
            hc.radius = best_r;
            hc.score = static_cast<float>(cand.votes);
            circles.push_back(hc);
        }
    }

    return circles;
}

} // namespace stv::cv
