#include "stv/cv/surf_feature_engine.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace stv::cv {

namespace {

// Evaluates sum of pixel values in rectangle [r1, r2] x [c1, c2] in O(1)
inline int64_t query_box_sum(
    const int64_t* integral, int32_t stride_w,
    int32_t r1, int32_t c1, int32_t r2, int32_t c2,
    int32_t img_w, int32_t img_h
) noexcept {
    const int32_t min_r = std::clamp(r1, 0, img_h - 1);
    const int32_t max_r = std::clamp(r2, 0, img_h - 1);
    const int32_t min_c = std::clamp(c1, 0, img_w - 1);
    const int32_t max_c = std::clamp(c2, 0, img_w - 1);

    if (min_r > max_r || min_c > max_c) return 0;

    const int64_t A = integral[min_r * stride_w + min_c];
    const int64_t B = integral[min_r * stride_w + (max_c + 1)];
    const int64_t C = integral[(max_r + 1) * stride_w + min_c];
    const int64_t D = integral[(max_r + 1) * stride_w + (max_c + 1)];

    return D - B - C + A;
}

// Computes 2D integral image with int64 accumulator
std::vector<int64_t> build_integral_image(const ImageView<const uint8_t>& gray) {
    const int32_t w = gray.width;
    const int32_t h = gray.height;
    const int32_t int_w = w + 1;
    const int32_t int_h = h + 1;

    std::vector<int64_t> integral(static_cast<size_t>(int_w) * static_cast<size_t>(int_h), 0);

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* row = gray.row_ptr(y);
        int64_t row_sum = 0;
        const int64_t* prev_int_row = integral.data() + (y * int_w);
        int64_t* curr_int_row = integral.data() + ((y + 1) * int_w);

        for (int32_t x = 0; x < w; ++x) {
            row_sum += row[x];
            curr_int_row[x + 1] = prev_int_row[x + 1] + row_sum;
        }
    }

    return integral;
}

// Computes approximate Hessian determinant using box filters of size L at (x, y)
inline float compute_hessian_det(
    const int64_t* integral, int32_t int_w,
    int32_t x, int32_t y, int32_t L,
    int32_t img_w, int32_t img_h
) noexcept {
    const int32_t lobe_w = L / 3;
    const int32_t lobe_h = 2 * lobe_w - 1;
    const int32_t half_L = L / 2;

    // Dxx: 3 vertical lobes
    const int64_t dxx_center = query_box_sum(
        integral, int_w,
        y - lobe_h / 2, x - lobe_w / 2,
        y + lobe_h / 2, x + lobe_w / 2,
        img_w, img_h
    );
    const int64_t dxx_total = query_box_sum(
        integral, int_w,
        y - lobe_h / 2, x - half_L,
        y + lobe_h / 2, x + half_L,
        img_w, img_h
    );
    const float Dxx = static_cast<float>(dxx_total - 3 * dxx_center);

    // Dyy: 3 horizontal lobes
    const int64_t dyy_center = query_box_sum(
        integral, int_w,
        y - lobe_w / 2, x - lobe_h / 2,
        y + lobe_w / 2, x + lobe_h / 2,
        img_w, img_h
    );
    const int64_t dyy_total = query_box_sum(
        integral, int_w,
        y - half_L, x - lobe_h / 2,
        y + half_L, x + lobe_h / 2,
        img_w, img_h
    );
    const float Dyy = static_cast<float>(dyy_total - 3 * dyy_center);

    // Dxy: 4 corner boxes with alternating signs
    const int32_t box_s = lobe_w;
    const int64_t top_left = query_box_sum(integral, int_w, y - box_s - 1, x - box_s - 1, y - 1, x - 1, img_w, img_h);
    const int64_t top_right = query_box_sum(integral, int_w, y - box_s - 1, x + 1, y - 1, x + box_s + 1, img_w, img_h);
    const int64_t bot_left = query_box_sum(integral, int_w, y + 1, x - box_s - 1, y + box_s + 1, x - 1, img_w, img_h);
    const int64_t bot_right = query_box_sum(integral, int_w, y + 1, x + 1, y + box_s + 1, x + box_s + 1, img_w, img_h);

    const float Dxy = static_cast<float>(top_left + bot_right - top_right - bot_left);

    // Normalization factor: 1.0 / (L * L)
    const float norm = 1.0f / static_cast<float>(L * L);
    const float norm_dxx = Dxx * norm;
    const float norm_dyy = Dyy * norm;
    const float norm_dxy = Dxy * norm;

    return (norm_dxx * norm_dyy) - (0.912f * norm_dxy * norm_dxy);
}

} // anonymous namespace

SurfResult detect_and_compute_surf(
    const ImageView<const uint8_t>& gray,
    const SurfParams& params,
    ScratchArena* /*scratch*/
) {
    if (gray.empty() || gray.width < 16 || gray.height < 16) {
        return {};
    }

    const int32_t width = gray.width;
    const int32_t height = gray.height;
    const int32_t int_w = width + 1;
    const auto integral = build_integral_image(gray);

    const int32_t n_octaves = std::clamp(params.n_octaves, 1, 4);
    const int32_t n_layers = std::clamp(params.n_octave_layers, 3, 5);
    const float hessian_thresh = params.hessian_threshold;

    // Filter sizes per octave
    // Octave 0: 9, 15, 21, 27
    // Octave 1: 15, 27, 39, 51
    // Octave 2: 27, 51, 75, 99
    // Octave 3: 51, 99, 147, 195
    struct LayerResponse {
        int32_t filter_size;
        float scale;
        std::vector<float> det_map;
    };

    struct Candidate {
        float x, y;
        float size;
        float angle;
        float response;
        int32_t octave;
    };
    std::vector<Candidate> candidates;

    for (int32_t o = 0; o < n_octaves; ++o) {
        const int32_t step = 6 * (1 << o);
        std::vector<LayerResponse> layers(n_layers);

        for (int32_t l = 0; l < n_layers; ++l) {
            int32_t f_size = 9 + (l * step);
            if (o > 0) {
                const int32_t base_f = 9 + ((l + 1) * (6 * (1 << (o - 1))));
                f_size = base_f + (l * (6 * (1 << o)));
            }
            layers[l].filter_size = f_size;
            layers[l].scale = 1.2f * (static_cast<float>(f_size) / 9.0f);
            layers[l].det_map.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0.0f);

            const int32_t border = f_size / 2 + 1;
            for (int32_t y = border; y < height - border; ++y) {
                float* row = layers[l].det_map.data() + (y * width);
                for (int32_t x = border; x < width - border; ++x) {
                    row[x] = compute_hessian_det(integral.data(), int_w, x, y, f_size, width, height);
                }
            }
        }

        // Extrema detection across adjacent scale layers [1 .. n_layers - 2]
        for (int32_t l = 1; l < n_layers - 1; ++l) {
            const auto& prev = layers[l - 1];
            const auto& curr = layers[l];
            const auto& next = layers[l + 1];
            const int32_t border = curr.filter_size / 2 + 2;

            for (int32_t y = border; y < height - border; ++y) {
                for (int32_t x = border; x < width - border; ++x) {
                    const float val = curr.det_map[y * width + x];
                    if (val < hessian_thresh) continue;

                    bool is_max = true;
                    for (int32_t dl = -1; dl <= 1 && is_max; ++dl) {
                        const auto& plane = (dl == -1) ? prev.det_map : ((dl == 0) ? curr.det_map : next.det_map);
                        for (int32_t dy = -1; dy <= 1 && is_max; ++dy) {
                            for (int32_t dx = -1; dx <= 1; ++dx) {
                                if (dl == 0 && dy == 0 && dx == 0) continue;
                                if (val <= plane[(y + dy) * width + (x + dx)]) {
                                    is_max = false;
                                    break;
                                }
                            }
                        }
                    }

                    if (is_max) {
                        candidates.push_back({
                            static_cast<float>(x),
                            static_cast<float>(y),
                            curr.scale * 2.5f,
                            0.0f,
                            val,
                            o
                        });
                    }
                }
            }
        }
    }

    const int32_t num_kps = static_cast<int32_t>(candidates.size());
    SurfResult result;
    result.keypoints.reserve(num_kps);
    result.descriptors.allocate_float(num_kps, 64, DescriptorMetric::L2);

    // Compute Haar orientation and 64-D descriptor
    for (int32_t i = 0; i < num_kps; ++i) {
        auto& cand = candidates[i];
        const int32_t px = static_cast<int32_t>(std::round(cand.x));
        const int32_t py = static_cast<int32_t>(std::round(cand.y));
        const int32_t scale_s = std::max(1, static_cast<int32_t>(std::round(cand.size / 2.5f)));

        // Step 1: Orientation calculation via Haar wavelets
        float best_angle = 0.0f;
        if (!params.upright) {
            const int32_t radius = 6 * scale_s;
            struct HaarResponse {
                float dx, dy;
                float angle;
            };
            std::vector<HaarResponse> responses;

            for (int32_t ry = -radius; ry <= radius; ry += scale_s) {
                for (int32_t rx = -radius; rx <= radius; rx += scale_s) {
                    if (rx * rx + ry * ry > radius * radius) continue;
                    const int32_t cx = px + rx;
                    const int32_t cy = py + ry;
                    if (cx - 2 * scale_s < 0 || cy - 2 * scale_s < 0 ||
                        cx + 2 * scale_s >= width || cy + 2 * scale_s >= height) {
                        continue;
                    }

                    // Haar dx (horizontal)
                    const int64_t h_pos = query_box_sum(integral.data(), int_w, cy - scale_s, cx, cy + scale_s, cx + scale_s, width, height);
                    const int64_t h_neg = query_box_sum(integral.data(), int_w, cy - scale_s, cx - scale_s, cy + scale_s, cx, width, height);
                    const float hdx = static_cast<float>(h_pos - h_neg);

                    // Haar dy (vertical)
                    const int64_t v_pos = query_box_sum(integral.data(), int_w, cy, cx - scale_s, cy + scale_s, cx + scale_s, width, height);
                    const int64_t v_neg = query_box_sum(integral.data(), int_w, cy - scale_s, cx - scale_s, cy, cx + scale_s, width, height);
                    const float hdy = static_cast<float>(v_pos - v_neg);

                    const float weight = std::exp(-static_cast<float>(rx * rx + ry * ry) / (2.0f * (2.0f * scale_s) * (2.0f * scale_s)));
                    float ang = std::atan2(hdy, hdx);
                    if (ang < 0.0f) ang += 2.0f * static_cast<float>(M_PI);

                    responses.push_back({hdx * weight, hdy * weight, ang});
                }
            }

            // Sliding window of size pi / 3 (60 degrees)
            const float win_size = static_cast<float>(M_PI) / 3.0f;
            float max_len = 0.0f;

            for (float t = 0.0f; t < 2.0f * static_cast<float>(M_PI); t += 0.15f) {
                float sum_x = 0.0f;
                float sum_y = 0.0f;

                for (const auto& r : responses) {
                    float diff = std::abs(r.angle - t);
                    if (diff > static_cast<float>(M_PI)) diff = 2.0f * static_cast<float>(M_PI) - diff;
                    if (diff <= win_size * 0.5f) {
                        sum_x += r.dx;
                        sum_y += r.dy;
                    }
                }

                const float len = sum_x * sum_x + sum_y * sum_y;
                if (len > max_len) {
                    max_len = len;
                    best_angle = std::atan2(sum_y, sum_x) * 180.0f / static_cast<float>(M_PI);
                }
            }
        }

        cand.angle = best_angle;
        result.keypoints.emplace_back(cand.x, cand.y, cand.size, cand.angle, cand.response, cand.octave, -1);

        // Step 2: 64-D Descriptor extraction (4x4 sub-regions)
        const float rad = cand.angle * static_cast<float>(M_PI) / 180.0f;
        const float cos_t = std::cos(rad);
        const float sin_t = std::sin(rad);

        float desc[64] = {0.0f};

        for (int32_t sy = 0; sy < 4; ++sy) {
            for (int32_t sx = 0; sx < 4; ++sx) {
                float sum_dx = 0.0f;
                float sum_dy = 0.0f;
                float sum_abs_dx = 0.0f;
                float sum_abs_dy = 0.0f;

                // Sample 5x5 grid in each sub-region
                for (int32_t py_i = 0; py_i < 5; ++py_i) {
                    for (int32_t px_i = 0; px_i < 5; ++px_i) {
                        // Offset from center in rotated keypoint frame
                        const float rx_f = (static_cast<float>(sx - 2) * 5.0f + static_cast<float>(px_i)) * scale_s;
                        const float ry_f = (static_cast<float>(sy - 2) * 5.0f + static_cast<float>(py_i)) * scale_s;

                        const int32_t sample_x = px + static_cast<int32_t>(std::round(rx_f * cos_t - ry_f * sin_t));
                        const int32_t sample_y = py + static_cast<int32_t>(std::round(rx_f * sin_t + ry_f * cos_t));

                        if (sample_x - scale_s < 0 || sample_y - scale_s < 0 ||
                            sample_x + scale_s >= width || sample_y + scale_s >= height) {
                            continue;
                        }

                        // Haar wavelets at scale s
                        const int64_t h_pos = query_box_sum(integral.data(), int_w, sample_y - scale_s, sample_x, sample_y + scale_s, sample_x + scale_s, width, height);
                        const int64_t h_neg = query_box_sum(integral.data(), int_w, sample_y - scale_s, sample_x - scale_s, sample_y + scale_s, sample_x, width, height);
                        const float raw_dx = static_cast<float>(h_pos - h_neg);

                        const int64_t v_pos = query_box_sum(integral.data(), int_w, sample_y, sample_x - scale_s, sample_y + scale_s, sample_x + scale_s, width, height);
                        const int64_t v_neg = query_box_sum(integral.data(), int_w, sample_y - scale_s, sample_x - scale_s, sample_y, sample_x + scale_s, width, height);
                        const float raw_dy = static_cast<float>(v_pos - v_neg);

                        // Rotate wavelets to match keypoint orientation
                        const float rot_dx = cos_t * raw_dx + sin_t * raw_dy;
                        const float rot_dy = -sin_t * raw_dx + cos_t * raw_dy;

                        sum_dx += rot_dx;
                        sum_dy += rot_dy;
                        sum_abs_dx += std::abs(rot_dx);
                        sum_abs_dy += std::abs(rot_dy);
                    }
                }

                const int32_t sub_idx = (sy * 4 + sx) * 4;
                desc[sub_idx + 0] = sum_dx;
                desc[sub_idx + 1] = sum_dy;
                desc[sub_idx + 2] = sum_abs_dx;
                desc[sub_idx + 3] = sum_abs_dy;
            }
        }

        // L2 Unit Normalization
        float norm = 0.0f;
        for (int32_t d = 0; d < 64; ++d) norm += desc[d] * desc[d];
        norm = std::sqrt(std::max(1e-7f, norm));
        const float inv_norm = 1.0f / norm;

        float* out_desc = result.descriptors.row_f32(i);
        for (int32_t d = 0; d < 64; ++d) {
            out_desc[d] = desc[d] * inv_norm;
        }
    }

    return result;
}

SurfResult detect_and_compute_surf(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes,
    const SurfParams& params,
    ScratchArena* scratch
) {
    if (!gray || width <= 0 || height <= 0) return {};
    const int32_t stride = (stride_bytes <= 0) ? width : stride_bytes;
    ImageView<const uint8_t> view(gray, width, height, stride, 1, PixelFormat::GRAY8, ColorSpace::LINEAR);
    return detect_and_compute_surf(view, params, scratch);
}

} // namespace stv::cv
