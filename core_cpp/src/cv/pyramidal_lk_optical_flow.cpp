#include "stv/cv/pyramidal_lk_optical_flow.hpp"

#include <cmath>
#include <vector>
#include <algorithm>

namespace stv::cv {

namespace {

// Bilinear sub-pixel sampling on float/uint8 buffer
inline float sample_bilinear(const uint8_t* img, int32_t w, int32_t h, float x, float y) {
    if (x < 0.0f || x >= static_cast<float>(w - 1) || y < 0.0f || y >= static_cast<float>(h - 1)) {
        return 0.0f;
    }
    int32_t x0 = static_cast<int32_t>(x);
    int32_t y0 = static_cast<int32_t>(y);
    int32_t x1 = x0 + 1;
    int32_t y1 = y0 + 1;

    float fx = x - static_cast<float>(x0);
    float fy = y - static_cast<float>(y0);

    float p00 = static_cast<float>(img[y0 * w + x0]);
    float p10 = static_cast<float>(img[y0 * w + x1]);
    float p01 = static_cast<float>(img[y1 * w + x0]);
    float p11 = static_cast<float>(img[y1 * w + x1]);

    return (1.0f - fx) * (1.0f - fy) * p00 +
           fx * (1.0f - fy) * p10 +
           (1.0f - fx) * fy * p01 +
           fx * fy * p11;
}

struct ImagePyramid {
    std::vector<std::vector<uint8_t>> levels;
    std::vector<int32_t> widths;
    std::vector<int32_t> heights;
};

ImagePyramid build_pyramid(const uint8_t* img, int32_t w, int32_t h, int32_t max_level) {
    ImagePyramid pyr;
    pyr.levels.resize(max_level + 1);
    pyr.widths.resize(max_level + 1);
    pyr.heights.resize(max_level + 1);

    pyr.widths[0] = w;
    pyr.heights[0] = h;
    pyr.levels[0].assign(img, img + w * h);

    for (int32_t l = 1; l <= max_level; ++l) {
        int32_t pw = pyr.widths[l - 1];
        int32_t ph = pyr.heights[l - 1];
        int32_t nw = pw / 2;
        int32_t nh = ph / 2;
        if (nw <= 2 || nh <= 2) {
            pyr.levels.resize(l);
            pyr.widths.resize(l);
            pyr.heights.resize(l);
            break;
        }

        pyr.widths[l] = nw;
        pyr.heights[l] = nh;
        pyr.levels[l].resize(nw * nh);

        const uint8_t* p_src = pyr.levels[l - 1].data();
        uint8_t* p_dst = pyr.levels[l].data();

        // 2x2 box downsampling
        for (int32_t ny = 0; ny < nh; ++ny) {
            for (int32_t nx = 0; nx < nw; ++nx) {
                int32_t sy = ny * 2;
                int32_t sx = nx * 2;
                int32_t sum = static_cast<int32_t>(p_src[sy * pw + sx]) +
                              static_cast<int32_t>(p_src[sy * pw + (sx + 1)]) +
                              static_cast<int32_t>(p_src[(sy + 1) * pw + sx]) +
                              static_cast<int32_t>(p_src[(sy + 1) * pw + (sx + 1)]);
                p_dst[ny * nw + nx] = static_cast<uint8_t>(sum / 4);
            }
        }
    }

    return pyr;
}

// Single-directional Lucas-Kanade tracking across pyramid
void track_lk_directional(
    const ImagePyramid& pyr1, const ImagePyramid& pyr2,
    const std::vector<Point2f>& pts_in, std::vector<Point2f>& pts_out,
    std::vector<uint8_t>& status, int32_t win_size
) {
    const size_t n_pts = pts_in.size();
    pts_out.resize(n_pts);
    status.assign(n_pts, 1);

    const int32_t rad = win_size / 2;
    const int32_t max_pyr_level = static_cast<int32_t>(pyr1.levels.size()) - 1;
    const int32_t max_iters = 10;
    const float min_det = 1e-4f;

    for (size_t i = 0; i < n_pts; ++i) {
        float vx = 0.0f;
        float vy = 0.0f;

        bool pt_ok = true;

        for (int32_t l = max_pyr_level; l >= 0 && pt_ok; --l) {
            float scale = std::pow(0.5f, static_cast<float>(l));
            float p1_x = pts_in[i].x * scale;
            float p1_y = pts_in[i].y * scale;

            vx *= 2.0f;
            vy *= 2.0f;

            int32_t lw = pyr1.widths[l];
            int32_t lh = pyr1.heights[l];
            const uint8_t* img1 = pyr1.levels[l].data();
            const uint8_t* img2 = pyr2.levels[l].data();

            if (p1_x < static_cast<float>(rad) || p1_x >= static_cast<float>(lw - rad - 1) ||
                p1_y < static_cast<float>(rad) || p1_y >= static_cast<float>(lh - rad - 1)) {
                if (l == 0) {
                    pt_ok = false;
                }
                continue;
            }

            // Precompute template gradients and structure tensor M
            float A = 0.0f, B = 0.0f, C = 0.0f;
            std::vector<float> gx_patch;
            std::vector<float> gy_patch;
            std::vector<float> i1_patch;
            gx_patch.reserve(win_size * win_size);
            gy_patch.reserve(win_size * win_size);
            i1_patch.reserve(win_size * win_size);

            for (int32_t dy = -rad; dy <= rad; ++dy) {
                for (int32_t dx = -rad; dx <= rad; ++dx) {
                    float qx = p1_x + static_cast<float>(dx);
                    float qy = p1_y + static_cast<float>(dy);

                    float val1 = sample_bilinear(img1, lw, lh, qx, qy);
                    float val1_r = sample_bilinear(img1, lw, lh, qx + 1.0f, qy);
                    float val1_l = sample_bilinear(img1, lw, lh, qx - 1.0f, qy);
                    float val1_b = sample_bilinear(img1, lw, lh, qx, qy + 1.0f);
                    float val1_t = sample_bilinear(img1, lw, lh, qx, qy - 1.0f);

                    float ix = (val1_r - val1_l) * 0.5f;
                    float iy = (val1_b - val1_t) * 0.5f;

                    A += ix * ix;
                    B += iy * iy;
                    C += ix * iy;

                    i1_patch.push_back(val1);
                    gx_patch.push_back(ix);
                    gy_patch.push_back(iy);
                }
            }

            float det = A * B - C * C;
            if (det < min_det) {
                if (l == 0) {
                    pt_ok = false;
                }
                continue;
            }

            float inv_A = B / det;
            float inv_B = A / det;
            float inv_C = -C / det;

            // Gauss-Newton iterations
            for (int32_t iter = 0; iter < max_iters; ++iter) {
                float cur_x = p1_x + vx;
                float cur_y = p1_y + vy;

                if (cur_x < static_cast<float>(rad) || cur_x >= static_cast<float>(lw - rad - 1) ||
                    cur_y < static_cast<float>(rad) || cur_y >= static_cast<float>(lh - rad - 1)) {
                    if (l == 0) {
                        pt_ok = false;
                    }
                    break;
                }

                float err_x = 0.0f;
                float err_y = 0.0f;
                size_t p_idx = 0;

                for (int32_t dy = -rad; dy <= rad; ++dy) {
                    for (int32_t dx = -rad; dx <= rad; ++dx) {
                        float qx2 = cur_x + static_cast<float>(dx);
                        float qy2 = cur_y + static_cast<float>(dy);
                        float val2 = sample_bilinear(img2, lw, lh, qx2, qy2);

                        float diff = val2 - i1_patch[p_idx];
                        float ix = gx_patch[p_idx];
                        float iy = gy_patch[p_idx];

                        err_x += ix * diff;
                        err_y += iy * diff;
                        p_idx++;
                    }
                }

                float step_x = -(inv_A * err_x + inv_C * err_y);
                float step_y = -(inv_C * err_x + inv_B * err_y);

                vx += step_x;
                vy += step_y;

                if (step_x * step_x + step_y * step_y < 1e-4f) {
                    break;
                }
            }
        }

        if (pt_ok) {
            pts_out[i].x = pts_in[i].x + vx;
            pts_out[i].y = pts_in[i].y + vy;
            status[i] = 1;
        } else {
            pts_out[i] = pts_in[i];
            status[i] = 0;
        }
    }
}

} // namespace

void calc_optical_flow_pyr_lk(
    const uint8_t* prev_img, const uint8_t* next_img, int32_t w, int32_t h,
    const std::vector<Point2f>& prev_pts, std::vector<Point2f>& next_pts,
    std::vector<uint8_t>& status_out, int32_t win_size, int32_t max_level
) {
    if (!prev_img || !next_img || w <= 4 || h <= 4 || prev_pts.empty()) {
        next_pts = prev_pts;
        status_out.assign(prev_pts.size(), 0);
        return;
    }

    ImagePyramid pyr1 = build_pyramid(prev_img, w, h, max_level);
    ImagePyramid pyr2 = build_pyramid(next_img, w, h, max_level);

    // Forward pass: prev -> next
    std::vector<Point2f> fwd_pts;
    std::vector<uint8_t> fwd_status;
    track_lk_directional(pyr1, pyr2, prev_pts, fwd_pts, fwd_status, win_size);

    // Backward pass: next -> prev (Forward-Backward consistency check)
    std::vector<Point2f> bwd_pts;
    std::vector<uint8_t> bwd_status;
    track_lk_directional(pyr2, pyr1, fwd_pts, bwd_pts, bwd_status, win_size);

    const size_t n = prev_pts.size();
    next_pts = fwd_pts;
    status_out.resize(n);

    constexpr float FB_THRESH_SQ = 1.5f * 1.5f;

    for (size_t i = 0; i < n; ++i) {
        if (fwd_status[i] && bwd_status[i]) {
            float dx = prev_pts[i].x - bwd_pts[i].x;
            float dy = prev_pts[i].y - bwd_pts[i].y;
            float d2 = dx * dx + dy * dy;

            if (d2 <= FB_THRESH_SQ &&
                next_pts[i].x >= 0.0f && next_pts[i].x < static_cast<float>(w) &&
                next_pts[i].y >= 0.0f && next_pts[i].y < static_cast<float>(h)) {
                status_out[i] = 1;
            } else {
                status_out[i] = 0;
            }
        } else {
            status_out[i] = 0;
        }
    }
}

} // namespace stv::cv
