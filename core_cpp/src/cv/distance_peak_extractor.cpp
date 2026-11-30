#include "stv/cv/distance_peak_extractor.hpp"
#include <algorithm>
#include <cmath>
#include <queue>

namespace stv::cv {

PeakResult extract_distance_peaks(
    const float* edt_map,
    int32_t width,
    int32_t height,
    const DistancePeakParams& params,
    ScratchArena* scratch
) {
    (void)scratch;

    if (!edt_map || width <= 0 || height <= 0) {
        return {};
    }

    const int32_t total_pixels = width * height;

    // 1. Compute global maximum distance
    float max_edt = 0.0f;
    for (int32_t i = 0; i < total_pixels; ++i) {
        if (edt_map[i] > max_edt) {
            max_edt = edt_map[i];
        }
    }

    if (max_edt < params.min_peak_height) {
        return { {}, std::vector<int32_t>(total_pixels, 0), width, height, max_edt };
    }

    const float tau = std::max(params.min_peak_height, params.relative_threshold * max_edt);

    // 2. Identify local maxima and plateau centroids
    std::vector<uint8_t> visited(total_pixels, 0);
    std::vector<PeakPoint> candidates;

    const int32_t dx8[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int32_t dy8[8] = {-1, -1, -1,  0, 0,  1, 1, 1};

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const int32_t idx = y * width + x;
            if (visited[idx] || edt_map[idx] < tau) {
                continue;
            }

            const float seed_val = edt_map[idx];
            bool is_max = true;

            // BFS exploration of constant-elevation plateau
            std::vector<int32_t> plateau;
            std::queue<int32_t> q;

            plateau.push_back(idx);
            q.push(idx);
            visited[idx] = 1;

            double sum_x = x;
            double sum_y = y;

            while (!q.empty()) {
                const int32_t curr = q.front();
                q.pop();

                const int32_t cx = curr % width;
                const int32_t cy = curr / width;

                for (int32_t d = 0; d < 8; ++d) {
                    const int32_t nx = cx + dx8[d];
                    const int32_t ny = cy + dy8[d];

                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                        continue;
                    }

                    const int32_t nidx = ny * width + nx;
                    const float nval = edt_map[nidx];

                    if (nval > seed_val + 1e-4f) {
                        is_max = false; // Neighbor is strictly higher; entire plateau is rejected
                    } else if (std::abs(nval - seed_val) <= 1e-4f && !visited[nidx]) {
                        visited[nidx] = 1;
                        plateau.push_back(nidx);
                        q.push(nidx);
                        sum_x += nx;
                        sum_y += ny;
                    }
                }
            }

            if (is_max && !plateau.empty()) {
                const float centroid_x = static_cast<float>(sum_x / static_cast<double>(plateau.size()));
                const float centroid_y = static_cast<float>(sum_y / static_cast<double>(plateau.size()));
                candidates.push_back(PeakPoint{centroid_x, centroid_y, seed_val, 0});
            }
        }
    }

    if (candidates.empty()) {
        return { {}, std::vector<int32_t>(total_pixels, 0), width, height, max_edt };
    }

    // 3. Sort candidates descending by value (deterministic tie-break by y then x)
    std::sort(candidates.begin(), candidates.end(), [](const PeakPoint& a, const PeakPoint& b) noexcept {
        if (std::abs(a.value - b.value) > 1e-4f) {
            return a.value > b.value;
        }
        if (std::abs(a.y - b.y) > 1e-4f) {
            return a.y < b.y;
        }
        return a.x < b.x;
    });

    // 4. Greedy NMS filtering with min_distance
    std::vector<PeakPoint> selected;
    const float min_dist_sq = params.min_distance * params.min_distance;

    for (const auto& cand : candidates) {
        bool keep = true;
        for (const auto& sel : selected) {
            const float dx = cand.x - sel.x;
            const float dy = cand.y - sel.y;
            if (dx * dx + dy * dy < min_dist_sq) {
                keep = false;
                break;
            }
        }
        if (keep) {
            selected.push_back(cand);
        }
    }

    // 5. Construct watershed marker map
    std::vector<int32_t> marker_map(total_pixels, 0);
    for (size_t i = 0; i < selected.size(); ++i) {
        selected[i].label_id = static_cast<int32_t>(i + 1);
        const int32_t px = std::clamp(static_cast<int32_t>(std::round(selected[i].x)), 0, width - 1);
        const int32_t py = std::clamp(static_cast<int32_t>(std::round(selected[i].y)), 0, height - 1);
        marker_map[py * width + px] = selected[i].label_id;
    }

    return PeakResult{
        std::move(selected),
        std::move(marker_map),
        width,
        height,
        max_edt
    };
}

} // namespace stv::cv
