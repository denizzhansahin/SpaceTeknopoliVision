#include "stv/cv/sift_feature_engine.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace stv::cv {

namespace {

// Evaluates 1D Gaussian kernel coefficients
std::vector<float> make_gaussian_kernel_1d(float sigma) {
    const int32_t radius = std::max(1, static_cast<int32_t>(std::ceil(3.0f * sigma)));
    const int32_t size = 2 * radius + 1;
    std::vector<float> kernel(size);

    const float two_sigma_sq = 2.0f * sigma * sigma;
    float sum = 0.0f;

    for (int32_t i = -radius; i <= radius; ++i) {
        const float val = std::exp(-static_cast<float>(i * i) / two_sigma_sq);
        kernel[i + radius] = val;
        sum += val;
    }

    const float inv_sum = 1.0f / sum;
    for (int32_t i = 0; i < size; ++i) {
        kernel[i] *= inv_sum;
    }

    return kernel;
}

// Separable Gaussian blur on float image
void gaussian_blur_float(
    const float* src, int32_t w, int32_t h,
    float* dst, float sigma
) {
    const auto k1d = make_gaussian_kernel_1d(sigma);
    const int32_t radius = static_cast<int32_t>(k1d.size()) / 2;

    std::vector<float> tmp(static_cast<size_t>(w) * static_cast<size_t>(h));

    // Horizontal pass
    for (int32_t y = 0; y < h; ++y) {
        const float* s_row = src + (y * w);
        float* t_row = tmp.data() + (y * w);

        for (int32_t x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int32_t k = -radius; k <= radius; ++k) {
                const int32_t px = std::clamp(x + k, 0, w - 1);
                sum += s_row[px] * k1d[k + radius];
            }
            t_row[x] = sum;
        }
    }

    // Vertical pass
    for (int32_t y = 0; y < h; ++y) {
        float* d_row = dst + (y * w);

        for (int32_t x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int32_t k = -radius; k <= radius; ++k) {
                const int32_t py = std::clamp(y + k, 0, h - 1);
                sum += tmp[py * w + x] * k1d[k + radius];
            }
            d_row[x] = sum;
        }
    }
}

// Solves 3x3 symmetric linear system H * d = -g via Cramer's rule
bool solve_3x3(const float H[3][3], const float g[3], float d[3]) noexcept {
    const float det = H[0][0] * (H[1][1] * H[2][2] - H[1][2] * H[2][1]) -
                      H[0][1] * (H[1][0] * H[2][2] - H[1][2] * H[2][0]) +
                      H[0][2] * (H[1][0] * H[2][1] - H[1][1] * H[2][0]);

    if (std::abs(det) < 1e-7f) return false;
    const float inv_det = 1.0f / det;

    const float b0 = -g[0];
    const float b1 = -g[1];
    const float b2 = -g[2];

    d[0] = (b0 * (H[1][1] * H[2][2] - H[1][2] * H[2][1]) -
            H[0][1] * (b1 * H[2][2] - H[1][2] * b2) +
            H[0][2] * (b1 * H[2][1] - H[1][1] * b2)) * inv_det;

    d[1] = (H[0][0] * (b1 * H[2][2] - H[1][2] * b2) -
            b0 * (H[1][0] * H[2][2] - H[1][2] * H[2][0]) +
            H[0][2] * (H[1][0] * b2 - b1 * H[2][0])) * inv_det;

    d[2] = (H[0][0] * (H[1][1] * b2 - b1 * H[2][1]) -
            H[0][1] * (H[1][0] * b2 - b1 * H[2][0]) +
            b0 * (H[1][0] * H[2][1] - H[1][1] * H[2][0])) * inv_det;

    return true;
}

} // anonymous namespace

SiftResult detect_and_compute_sift(
    const ImageView<const uint8_t>& gray,
    const SiftParams& params,
    ScratchArena* /*scratch*/
) {
    if (gray.empty() || gray.width < 16 || gray.height < 16) {
        return {};
    }

    const int32_t width = gray.width;
    const int32_t height = gray.height;
    const int32_t n_octaves = std::clamp(params.n_octaves, 1, 6);
    const int32_t S = std::clamp(params.n_octave_layers, 1, 5);
    const float contrast_thresh = params.contrast_threshold;
    const float edge_thresh = params.edge_threshold;
    const float edge_ratio = (edge_thresh + 1.0f) * (edge_thresh + 1.0f) / edge_thresh;

    // Convert input image to normalized float [0.0, 1.0]
    std::vector<float> base_img(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* row = gray.row_ptr(y);
        float* f_row = base_img.data() + (y * width);
        for (int32_t x = 0; x < width; ++x) {
            f_row[x] = static_cast<float>(row[x]) / 255.0f;
        }
    }

    struct OctaveData {
        int32_t w, h;
        float scale;
        std::vector<std::vector<float>> gauss; // S + 3 levels
        std::vector<std::vector<float>> dog;   // S + 2 levels
    };

    std::vector<OctaveData> octaves(n_octaves);
    const float k_factor = std::pow(2.0f, 1.0f / static_cast<float>(S));

    for (int32_t o = 0; o < n_octaves; ++o) {
        auto& oct = octaves[o];
        oct.scale = static_cast<float>(1 << o);
        oct.w = std::max(16, width >> o);
        oct.h = std::max(16, height >> o);
        const size_t plane_size = static_cast<size_t>(oct.w) * static_cast<size_t>(oct.h);

        oct.gauss.resize(S + 3);
        oct.dog.resize(S + 2);
        for (int32_t s = 0; s < S + 3; ++s) {
            oct.gauss[s].resize(plane_size);
        }
        for (int32_t s = 0; s < S + 2; ++s) {
            oct.dog[s].resize(plane_size);
        }

        // Base image for octave
        if (o == 0) {
            gaussian_blur_float(base_img.data(), oct.w, oct.h, oct.gauss[0].data(), params.sigma);
        } else {
            // Half-sample the S-th image of previous octave
            const auto& prev = octaves[o - 1];
            for (int32_t y = 0; y < oct.h; ++y) {
                const float* prev_row = prev.gauss[S].data() + ((2 * y) * prev.w);
                float* curr_row = oct.gauss[0].data() + (y * oct.w);
                for (int32_t x = 0; x < oct.w; ++x) {
                    curr_row[x] = prev_row[2 * x];
                }
            }
        }

        // Compute Gaussian pyramid levels
        float current_sigma = params.sigma;
        for (int32_t s = 1; s < S + 3; ++s) {
            const float next_sigma = current_sigma * k_factor;
            const float d_sigma = std::sqrt(std::max(0.01f, next_sigma * next_sigma - current_sigma * current_sigma));
            gaussian_blur_float(oct.gauss[s - 1].data(), oct.w, oct.h, oct.gauss[s].data(), d_sigma);
            current_sigma = next_sigma;
        }

        // Compute Difference of Gaussians (DoG)
        for (int32_t s = 0; s < S + 2; ++s) {
            const float* g1 = oct.gauss[s + 1].data();
            const float* g0 = oct.gauss[s].data();
            float* d = oct.dog[s].data();
            for (size_t i = 0; i < plane_size; ++i) {
                d[i] = g1[i] - g0[i];
            }
        }
    }

    struct Candidate {
        float x, y;
        float size;
        float angle;
        float response;
        int32_t octave;
        int32_t s_idx;
    };
    std::vector<Candidate> candidates;

    // Detect extrema and refine in 3D
    for (int32_t o = 0; o < n_octaves; ++o) {
        const auto& oct = octaves[o];
        const int32_t w = oct.w;
        const int32_t h = oct.h;

        for (int32_t s = 1; s <= S; ++s) {
            const float* d_prev = oct.dog[s - 1].data();
            const float* d_curr = oct.dog[s].data();
            const float* d_next = oct.dog[s + 1].data();

            for (int32_t y = 5; y < h - 5; ++y) {
                for (int32_t x = 5; x < w - 5; ++x) {
                    const float val = d_curr[y * w + x];
                    if (std::abs(val) < contrast_thresh * 0.8f) continue;

                    bool is_max = true;
                    bool is_min = true;

                    for (int32_t ds = -1; ds <= 1 && (is_max || is_min); ++ds) {
                        const float* plane = (ds == -1) ? d_prev : ((ds == 0) ? d_curr : d_next);
                        for (int32_t dy = -1; dy <= 1 && (is_max || is_min); ++dy) {
                            for (int32_t dx = -1; dx <= 1; ++dx) {
                                if (ds == 0 && dy == 0 && dx == 0) continue;
                                const float nval = plane[(y + dy) * w + (x + dx)];
                                if (val <= nval) is_max = false;
                                if (val >= nval) is_min = false;
                            }
                        }
                    }

                    if (!is_max && !is_min) continue;

                    // 3D Taylor Quadratic Refinement
                    float dx = (d_curr[y * w + (x + 1)] - d_curr[y * w + (x - 1)]) * 0.5f;
                    float dy = (d_curr[(y + 1) * w + x] - d_curr[(y - 1) * w + x]) * 0.5f;
                    float ds = (d_next[y * w + x] - d_prev[y * w + x]) * 0.5f;
                    float g[3] = {dx, dy, ds};

                    float dxx = d_curr[y * w + (x + 1)] + d_curr[y * w + (x - 1)] - 2.0f * val;
                    float dyy = d_curr[(y + 1) * w + x] + d_curr[(y - 1) * w + x] - 2.0f * val;
                    float dss = d_next[y * w + x] + d_prev[y * w + x] - 2.0f * val;

                    float dxy = (d_curr[(y + 1) * w + (x + 1)] - d_curr[(y + 1) * w + (x - 1)] -
                                 d_curr[(y - 1) * w + (x + 1)] + d_curr[(y - 1) * w + (x - 1)]) * 0.25f;
                    float dxs = (d_next[y * w + (x + 1)] - d_next[y * w + (x - 1)] -
                                 d_prev[y * w + (x + 1)] + d_prev[y * w + (x - 1)]) * 0.25f;
                    float dys = (d_next[(y + 1) * w + x] - d_next[(y - 1) * w + x] -
                                 d_prev[(y + 1) * w + x] + d_prev[(y - 1) * w + x]) * 0.25f;

                    float H[3][3] = {
                        {dxx, dxy, dxs},
                        {dxy, dyy, dys},
                        {dxs, dys, dss}
                    };

                    float delta[3];
                    if (!solve_3x3(H, g, delta)) continue;

                    if (std::abs(delta[0]) > 1.5f || std::abs(delta[1]) > 1.5f || std::abs(delta[2]) > 1.5f) {
                        continue;
                    }

                    // Contrast threshold check
                    const float contrast = val + 0.5f * (g[0] * delta[0] + g[1] * delta[1] + g[2] * delta[2]);
                    if (std::abs(contrast) < contrast_thresh) continue;

                    // Edge curvature test (Hessian determinant & trace)
                    const float tr = dxx + dyy;
                    const float det = dxx * dyy - dxy * dxy;
                    if (det <= 0.0f || (tr * tr / det) >= edge_ratio) continue;

                    // Orientation assignment via 36-bin gradient histogram
                    const float sig = params.sigma * std::pow(k_factor, static_cast<float>(s) + delta[2]);
                    const int32_t rad = std::max(1, static_cast<int32_t>(std::round(3.0f * 1.5f * sig)));

                    float hist[36] = {0.0f};
                    const auto& g_plane = oct.gauss[s];

                    for (int32_t ry = -rad; ry <= rad; ++ry) {
                        const int32_t py = y + ry;
                        if (py < 1 || py >= h - 1) continue;
                        for (int32_t rx = -rad; rx <= rad; ++rx) {
                            const int32_t px = x + rx;
                            if (px < 1 || px >= w - 1) continue;

                            const float gx = g_plane[py * w + (px + 1)] - g_plane[py * w + (px - 1)];
                            const float gy = g_plane[(py + 1) * w + px] - g_plane[(py - 1) * w + px];
                            const float mag = std::sqrt(gx * gx + gy * gy);
                            float ang = std::atan2(gy, gx) * 180.0f / static_cast<float>(M_PI);
                            if (ang < 0.0f) ang += 360.0f;

                            const int32_t bin = std::clamp(static_cast<int32_t>(std::floor(ang / 10.0f)), 0, 35);
                            const float weight = std::exp(-static_cast<float>(rx * rx + ry * ry) / (2.0f * (1.5f * sig) * (1.5f * sig)));
                            hist[bin] += mag * weight;
                        }
                    }

                    int32_t best_bin = 0;
                    float max_val = hist[0];
                    for (int32_t b = 1; b < 36; ++b) {
                        if (hist[b] > max_val) {
                            max_val = hist[b];
                            best_bin = b;
                        }
                    }

                    const float best_ang = (static_cast<float>(best_bin) + 0.5f) * 10.0f;
                    const float final_ang = (best_ang > 180.0f) ? (best_ang - 360.0f) : best_ang;

                    Candidate cand;
                    cand.x = (static_cast<float>(x) + delta[0]) * oct.scale;
                    cand.y = (static_cast<float>(y) + delta[1]) * oct.scale;
                    cand.size = sig * oct.scale * 2.0f;
                    cand.angle = final_ang;
                    cand.response = std::abs(contrast);
                    cand.octave = o;
                    cand.s_idx = s;
                    candidates.push_back(cand);
                }
            }
        }
    }

    const int32_t num_kps = static_cast<int32_t>(candidates.size());
    SiftResult result;
    result.keypoints.reserve(num_kps);
    result.descriptors.allocate_float(num_kps, 128, DescriptorMetric::L2);

    // Compute 128-D descriptors for each candidate
    for (int32_t i = 0; i < num_kps; ++i) {
        const auto& cand = candidates[i];
        result.keypoints.emplace_back(cand.x, cand.y, cand.size, cand.angle, cand.response, cand.octave, -1);

        const auto& oct = octaves[cand.octave];
        const int32_t w = oct.w;
        const int32_t h = oct.h;
        const auto& g_plane = oct.gauss[cand.s_idx];

        const float kp_x = cand.x / oct.scale;
        const float kp_y = cand.y / oct.scale;
        const float rad = cand.angle * static_cast<float>(M_PI) / 180.0f;
        const float cos_t = std::cos(-rad);
        const float sin_t = std::sin(-rad);

        const float hist_width = 3.0f * (cand.size / (2.0f * oct.scale));
        const int32_t radius = std::max(2, static_cast<int32_t>(std::round(hist_width * 1.414f * 2.5f)));

        float desc[128] = {0.0f};

        for (int32_t ry = -radius; ry <= radius; ++ry) {
            for (int32_t rx = -radius; rx <= radius; ++rx) {
                // Rotated coordinates in descriptor frame
                const float rot_x = (rx * cos_t - ry * sin_t) / hist_width;
                const float rot_y = (rx * sin_t + ry * cos_t) / hist_width;

                const float r_bin_x = rot_x + 2.0f - 0.5f;
                const float r_bin_y = rot_y + 2.0f - 0.5f;

                if (r_bin_x <= -1.0f || r_bin_x >= 4.0f || r_bin_y <= -1.0f || r_bin_y >= 4.0f) {
                    continue;
                }

                const int32_t px = static_cast<int32_t>(std::round(kp_x)) + rx;
                const int32_t py = static_cast<int32_t>(std::round(kp_y)) + ry;
                if (px < 1 || px >= w - 1 || py < 1 || py >= h - 1) continue;

                const float gx = g_plane[py * w + (px + 1)] - g_plane[py * w + (px - 1)];
                const float gy = g_plane[(py + 1) * w + px] - g_plane[(py - 1) * w + px];
                const float mag = std::sqrt(gx * gx + gy * gy);

                float ang = (std::atan2(gy, gx) * 180.0f / static_cast<float>(M_PI)) - cand.angle;
                while (ang < 0.0f) ang += 360.0f;
                while (ang >= 360.0f) ang -= 360.0f;
                const float r_bin_ang = ang * 8.0f / 360.0f;

                // Trilinear interpolation into 4x4x8 histogram bins
                const int32_t x0 = static_cast<int32_t>(std::floor(r_bin_x));
                const int32_t y0 = static_cast<int32_t>(std::floor(r_bin_y));
                const int32_t a0 = static_cast<int32_t>(std::floor(r_bin_ang)) % 8;

                const float fx = r_bin_x - x0;
                const float fy = r_bin_y - y0;
                const float fa = r_bin_ang - std::floor(r_bin_ang);

                for (int32_t xi = 0; xi <= 1; ++xi) {
                    const int32_t bin_x = x0 + xi;
                    if (bin_x < 0 || bin_x >= 4) continue;
                    const float wx = (xi == 0) ? (1.0f - fx) : fx;

                    for (int32_t yi = 0; yi <= 1; ++yi) {
                        const int32_t bin_y = y0 + yi;
                        if (bin_y < 0 || bin_y >= 4) continue;
                        const float wy = (yi == 0) ? (1.0f - fy) : fy;

                        for (int32_t ai = 0; ai <= 1; ++ai) {
                            const int32_t bin_a = (a0 + ai) % 8;
                            const float wa = (ai == 0) ? (1.0f - fa) : fa;

                            desc[(bin_y * 4 + bin_x) * 8 + bin_a] += mag * wx * wy * wa;
                        }
                    }
                }
            }
        }

        // 1st L2 normalization
        float norm1 = 0.0f;
        for (int32_t d = 0; d < 128; ++d) norm1 += desc[d] * desc[d];
        norm1 = std::sqrt(std::max(1e-7f, norm1));
        const float inv_norm1 = 1.0f / norm1;

        // Clip at 0.2 and 2nd L2 normalization
        float norm2 = 0.0f;
        for (int32_t d = 0; d < 128; ++d) {
            desc[d] = std::min(0.2f, desc[d] * inv_norm1);
            norm2 += desc[d] * desc[d];
        }
        norm2 = std::sqrt(std::max(1e-7f, norm2));
        const float inv_norm2 = 1.0f / norm2;

        float* out_desc = result.descriptors.row_f32(i);
        for (int32_t d = 0; d < 128; ++d) {
            out_desc[d] = desc[d] * inv_norm2;
        }
    }

    return result;
}

SiftResult detect_and_compute_sift(
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    int32_t stride_bytes,
    const SiftParams& params,
    ScratchArena* scratch
) {
    if (!gray || width <= 0 || height <= 0) return {};
    const int32_t stride = (stride_bytes <= 0) ? width : stride_bytes;
    ImageView<const uint8_t> view(gray, width, height, stride, 1, PixelFormat::GRAY8, ColorSpace::LINEAR);
    return detect_and_compute_sift(view, params, scratch);
}

} // namespace stv::cv
