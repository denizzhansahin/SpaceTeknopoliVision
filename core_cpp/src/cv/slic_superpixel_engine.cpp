#include "stv/cv/slic_superpixel_engine.hpp"
#include "stv/cv/perceptual_color_lab.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <queue>

namespace stv::cv {

namespace {

struct ClusterCenter {
    float l{0.0f};
    float a{0.0f};
    float b{0.0f};
    float x{0.0f};
    float y{0.0f};
};

} // anonymous namespace

SlicResult segment_slic(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const SlicParams& params,
    ScratchArena* scratch
) {
    (void)scratch;

    if (!rgb || width <= 0 || height <= 0) {
        return {};
    }

    const int32_t total_pixels = width * height;

    // 1. Convert sRGB to CIELab (L* in [0, 100], a* in [-128, 127], b* in [-128, 127])
    std::vector<float> lab(static_cast<size_t>(total_pixels) * 3);
    rgb_to_cielab_simd(rgb, lab.data(), width, height);

    // 2. Grid spacing S
    const int32_t target_k = std::clamp(params.num_superpixels, 1, total_pixels);
    const float step_f = std::sqrt(static_cast<float>(total_pixels) / static_cast<float>(target_k));
    const int32_t step = std::max(2, static_cast<int32_t>(std::round(step_f)));

    // 3. Initialize cluster centers on regular grid
    std::vector<ClusterCenter> centers;
    centers.reserve(static_cast<size_t>(target_k) + 16);

    for (int32_t cy = step / 2; cy < height; cy += step) {
        for (int32_t cx = step / 2; cx < width; cx += step) {
            // Find lowest gradient pixel in 3x3 neighborhood
            int32_t best_x = cx;
            int32_t best_y = cy;
            float min_grad = 1e30f;

            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t py = std::clamp(cy + dy, 1, height - 2);
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t px = std::clamp(cx + dx, 1, width - 2);

                    const float* lab_xp = &lab[((py * width) + px + 1) * 3];
                    const float* lab_xm = &lab[((py * width) + px - 1) * 3];
                    const float* lab_yp = &lab[(((py + 1) * width) + px) * 3];
                    const float* lab_ym = &lab[(((py - 1) * width) + px) * 3];

                    const float d_lx = lab_xp[0] - lab_xm[0];
                    const float d_ly = lab_yp[0] - lab_ym[0];
                    const float grad = d_lx * d_lx + d_ly * d_ly;

                    if (grad < min_grad) {
                        min_grad = grad;
                        best_x = px;
                        best_y = py;
                    }
                }
            }

            const float* p_lab = &lab[(best_y * width + best_x) * 3];
            centers.push_back(ClusterCenter{
                p_lab[0], p_lab[1], p_lab[2],
                static_cast<float>(best_x), static_cast<float>(best_y)
            });
        }
    }

    if (centers.empty()) {
        const float* p_lab = &lab[0];
        centers.push_back(ClusterCenter{p_lab[0], p_lab[1], p_lab[2], 0.0f, 0.0f});
    }

    const int32_t num_centers = static_cast<int32_t>(centers.size());
    const float inv_s = 1.0f / static_cast<float>(step);
    const float compactness_sq_inv_s2 = (params.compactness * inv_s) * (params.compactness * inv_s);

    std::vector<float> dist_buffer(total_pixels, 1e30f);
    std::vector<int32_t> labels(total_pixels, -1);

    // 4. K-Means Assignment Iterations
    const int32_t max_iters = std::max(1, params.max_iterations);

    for (int32_t iter = 0; iter < max_iters; ++iter) {
        std::fill(dist_buffer.begin(), dist_buffer.end(), 1e30f);

        for (int32_t k = 0; k < num_centers; ++k) {
            const auto& c = centers[k];
            const int32_t x_min = std::max(0, static_cast<int32_t>(c.x) - step);
            const int32_t x_max = std::min(width - 1, static_cast<int32_t>(c.x) + step);
            const int32_t y_min = std::max(0, static_cast<int32_t>(c.y) - step);
            const int32_t y_max = std::min(height - 1, static_cast<int32_t>(c.y) + step);

            for (int32_t y = y_min; y <= y_max; ++y) {
                const float dy = y - c.y;
                const float dy2 = dy * dy;

                for (int32_t x = x_min; x <= x_max; ++x) {
                    const int32_t idx = y * width + x;
                    const float* p_lab = &lab[idx * 3];

                    const float dl = p_lab[0] - c.l;
                    const float da = p_lab[1] - c.a;
                    const float db = p_lab[2] - c.b;
                    const float d_color = dl * dl + da * da + db * db;

                    const float dx = x - c.x;
                    const float d_space = dx * dx + dy2;

                    const float total_dist = d_color + (compactness_sq_inv_s2 * d_space);

                    if (total_dist < dist_buffer[idx]) {
                        dist_buffer[idx] = total_dist;
                        labels[idx] = k;
                    }
                }
            }
        }

        // Recompute cluster centers
        std::vector<double> sum_l(num_centers, 0.0);
        std::vector<double> sum_a(num_centers, 0.0);
        std::vector<double> sum_b(num_centers, 0.0);
        std::vector<double> sum_x(num_centers, 0.0);
        std::vector<double> sum_y(num_centers, 0.0);
        std::vector<int32_t> counts(num_centers, 0);

        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const int32_t idx = y * width + x;
                const int32_t k = labels[idx];
                if (k >= 0 && k < num_centers) {
                    const float* p_lab = &lab[idx * 3];
                    sum_l[k] += p_lab[0];
                    sum_a[k] += p_lab[1];
                    sum_b[k] += p_lab[2];
                    sum_x[k] += x;
                    sum_y[k] += y;
                    counts[k]++;
                }
            }
        }

        for (int32_t k = 0; k < num_centers; ++k) {
            if (counts[k] > 0) {
                const double inv_cnt = 1.0 / static_cast<double>(counts[k]);
                centers[k].l = static_cast<float>(sum_l[k] * inv_cnt);
                centers[k].a = static_cast<float>(sum_a[k] * inv_cnt);
                centers[k].b = static_cast<float>(sum_b[k] * inv_cnt);
                centers[k].x = static_cast<float>(sum_x[k] * inv_cnt);
                centers[k].y = static_cast<float>(sum_y[k] * inv_cnt);
            }
        }
    }

    // 5. Post-processing: Enforce connectivity
    // Relabel tiny islands (< min_element_size) to adjacent superpixel
    const int32_t min_size = std::max(1, params.min_element_size);
    std::vector<int32_t> final_labels(total_pixels, -1);
    int32_t label_counter = 0;

    const int32_t dx4[4] = {0, -1, 1, 0};
    const int32_t dy4[4] = {-1, 0, 0, 1};

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const int32_t start_idx = y * width + x;
            if (final_labels[start_idx] >= 0) {
                continue;
            }

            const int32_t original_k = labels[start_idx];
            int32_t adjacent_label = -1;

            // Find adjacent label from left/top if available
            if (x > 0 && final_labels[start_idx - 1] >= 0) {
                adjacent_label = final_labels[start_idx - 1];
            } else if (y > 0 && final_labels[start_idx - width] >= 0) {
                adjacent_label = final_labels[start_idx - width];
            }

            // BFS to gather connected component of original_k
            std::vector<int32_t> comp;
            std::queue<int32_t> q;

            final_labels[start_idx] = -2; // in-progress
            comp.push_back(start_idx);
            q.push(start_idx);

            while (!q.empty()) {
                const int32_t curr = q.front();
                q.pop();

                const int32_t cx = curr % width;
                const int32_t cy = curr / width;

                for (int32_t d = 0; d < 4; ++d) {
                    const int32_t nx = cx + dx4[d];
                    const int32_t ny = cy + dy4[d];

                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                        continue;
                    }

                    const int32_t nidx = ny * width + nx;
                    if (labels[nidx] == original_k && final_labels[nidx] == -1) {
                        final_labels[nidx] = -2;
                        comp.push_back(nidx);
                        q.push(nidx);
                    } else if (final_labels[nidx] >= 0 && adjacent_label < 0) {
                        adjacent_label = final_labels[nidx];
                    }
                }
            }

            // If component is large enough, give it a new label; else merge into adjacent
            int32_t assigned = (static_cast<int32_t>(comp.size()) >= min_size || adjacent_label < 0)
                               ? label_counter++
                               : adjacent_label;

            for (int32_t idx : comp) {
                final_labels[idx] = assigned;
            }
        }
    }

    return SlicResult{
        std::move(final_labels),
        width,
        height,
        label_counter
    };
}

} // namespace stv::cv
