#include "stv/cv/watershed_segmenter.hpp"
#include <algorithm>
#include <vector>
#include <unordered_set>

namespace stv::cv {

WatershedResult segment_watershed(
    const uint8_t* elevation,
    const int32_t* markers,
    int32_t width,
    int32_t height,
    const WatershedParams& params,
    ScratchArena* scratch
) {
    (void)scratch;

    if (!elevation || !markers || width <= 0 || height <= 0) {
        return {};
    }

    const int32_t total_pixels = width * height;
    std::vector<int32_t> labels(markers, markers + total_pixels);
    std::vector<uint8_t> in_queue(total_pixels, 0);

    // Neighbor offsets
    const int32_t dx4[4] = {0, -1, 1, 0};
    const int32_t dy4[4] = {-1, 0, 0, 1};

    const int32_t dx8[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int32_t dy8[8] = {-1, -1, -1,  0, 0,  1, 1, 1};

    const int32_t num_neighbors = (params.connectivity == WatershedConnectivity::EIGHT) ? 8 : 4;
    const int32_t* dx = (num_neighbors == 8) ? dx8 : dx4;
    const int32_t* dy = (num_neighbors == 8) ? dy8 : dy4;

    // 256-bucket hierarchical FIFO queue
    std::vector<std::vector<int32_t>> buckets(256);
    int32_t items_in_queue = 0;

    // 1. Initial border enrollment from initial markers
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const int32_t idx = y * width + x;
            if (labels[idx] <= 0) {
                continue;
            }

            for (int32_t d = 0; d < num_neighbors; ++d) {
                const int32_t nx = x + dx[d];
                const int32_t ny = y + dy[d];

                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    continue;
                }

                const int32_t nidx = ny * width + nx;
                if (labels[nidx] == 0 && !in_queue[nidx]) {
                    in_queue[nidx] = 1;
                    const uint8_t elev = elevation[nidx];
                    buckets[elev].push_back(nidx);
                    items_in_queue++;
                }
            }
        }
    }

    // 2. Priority immersion simulation flooding
    int32_t current_level = 0;

    while (items_in_queue > 0) {
        while (current_level < 256 && buckets[current_level].empty()) {
            ++current_level;
        }

        if (current_level >= 256) {
            break;
        }

        const int32_t curr = buckets[current_level].back();
        buckets[current_level].pop_back();
        --items_in_queue;
        in_queue[curr] = 0;

        const int32_t cx = curr % width;
        const int32_t cy = curr / width;

        int32_t assigned_label = 0;
        bool boundary_detected = false;

        for (int32_t d = 0; d < num_neighbors; ++d) {
            const int32_t nx = cx + dx[d];
            const int32_t ny = cy + dy[d];

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                continue;
            }

            const int32_t nidx = ny * width + nx;
            const int32_t n_lab = labels[nidx];

            if (n_lab > 0) {
                if (assigned_label == 0) {
                    assigned_label = n_lab;
                } else if (n_lab != assigned_label) {
                    boundary_detected = true;
                    break;
                }
            }
        }

        if (boundary_detected && params.produce_boundaries) {
            labels[curr] = params.boundary_label;
        } else if (assigned_label > 0) {
            labels[curr] = assigned_label;

            for (int32_t d = 0; d < num_neighbors; ++d) {
                const int32_t nx = cx + dx[d];
                const int32_t ny = cy + dy[d];

                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    continue;
                }

                const int32_t nidx = ny * width + nx;
                if (labels[nidx] == 0 && !in_queue[nidx]) {
                    in_queue[nidx] = 1;
                    const uint8_t next_elev = std::max(static_cast<uint8_t>(current_level), elevation[nidx]);
                    buckets[next_elev].push_back(nidx);
                    items_in_queue++;
                    if (next_elev < current_level) {
                        current_level = next_elev;
                    }
                }
            }
        }
    }

    // 3. Count unique labels
    std::unordered_set<int32_t> unique_regions;
    for (int32_t lab : labels) {
        if (lab > 0) {
            unique_regions.insert(lab);
        }
    }

    return WatershedResult{
        std::move(labels),
        width,
        height,
        static_cast<int32_t>(unique_regions.size())
    };
}

} // namespace stv::cv
