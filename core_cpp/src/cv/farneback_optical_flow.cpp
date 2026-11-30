#include "stv/cv/farneback_optical_flow.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace stv::cv {

namespace {

// Clamps coordinate to valid range [0, max_val - 1]
inline int32_t clamp_coord(int32_t c, int32_t max_val) noexcept {
    return std::max(0, std::min(c, max_val - 1));
}

// 1D Separable basis filters for quadratic polynomial expansion
struct PolyBasisFilters {
    std::vector<float> a0;
    std::vector<float> a1;
    std::vector<float> a2;
    int32_t radius{2};
};

PolyBasisFilters compute_basis_filters(int32_t poly_n, double poly_sigma) {
    PolyBasisFilters filters;
    const int32_t r = std::max(1, poly_n / 2);
    filters.radius = r;
    const int32_t ksize = 2 * r + 1;

    filters.a0.resize(ksize, 0.0f);
    filters.a1.resize(ksize, 0.0f);
    filters.a2.resize(ksize, 0.0f);

    const double sigma = std::max(0.1, poly_sigma);
    const double two_sigma_sq = 2.0 * sigma * sigma;

    double s0 = 0.0;
    double s2 = 0.0;
    double s4 = 0.0;

    std::vector<double> w(ksize, 0.0);
    for (int32_t i = 0; i < ksize; ++i) {
        const double x = static_cast<double>(i - r);
        const double weight = std::exp(-(x * x) / two_sigma_sq);
        w[i] = weight;
        s0 += weight;
        s2 += weight * (x * x);
        s4 += weight * (x * x * x * x);
    }

    const double det_g = s0 * s4 - s2 * s2;
    const double inv_det = (std::abs(det_g) > 1e-12) ? (1.0 / det_g) : 1.0;
    const double inv_s2 = (std::abs(s2) > 1e-12) ? (1.0 / s2) : 1.0;

    for (int32_t i = 0; i < ksize; ++i) {
        const double x = static_cast<double>(i - r);
        const double weight = w[i];
        filters.a0[i] = static_cast<float>(weight * (s4 - s2 * x * x) * inv_det);
        filters.a1[i] = static_cast<float>(weight * x * inv_s2);
        filters.a2[i] = static_cast<float>(weight * (-s2 + s0 * x * x) * inv_det);
    }

    return filters;
}

// Stores the 6 polynomial coefficients: r1 (c), r2 (bx), r3 (by), r4 (Axx), r5 (Ayy), r6 (2*Axy)
struct PolyCoeffs {
    std::vector<float> r1;
    std::vector<float> r2;
    std::vector<float> r3;
    std::vector<float> r4;
    std::vector<float> r5;
    std::vector<float> r6;
    int32_t width{0};
    int32_t height{0};

    void allocate(int32_t w, int32_t h) {
        width = w;
        height = h;
        const size_t sz = static_cast<size_t>(w) * h;
        r1.assign(sz, 0.0f);
        r2.assign(sz, 0.0f);
        r3.assign(sz, 0.0f);
        r4.assign(sz, 0.0f);
        r5.assign(sz, 0.0f);
        r6.assign(sz, 0.0f);
    }
};

void expand_polynomials(
    const uint8_t* img,
    int32_t w,
    int32_t h,
    const PolyBasisFilters& f,
    PolyCoeffs& out
) {
    out.allocate(w, h);
    const int32_t r = f.radius;
    const size_t sz = static_cast<size_t>(w) * h;

    // Temporary column-filtered buffers
    std::vector<float> t0(sz, 0.0f);
    std::vector<float> t1(sz, 0.0f);
    std::vector<float> t2(sz, 0.0f);

    // Pass 1: Vertical 1D convolutions along columns
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;

            for (int32_t k = -r; k <= r; ++k) {
                const int32_t sy = clamp_coord(y + k, h);
                const float val = static_cast<float>(img[sy * w + x]);
                const int32_t f_idx = k + r;
                sum0 += f.a0[f_idx] * val;
                sum1 += f.a1[f_idx] * val;
                sum2 += f.a2[f_idx] * val;
            }

            const size_t idx = static_cast<size_t>(y) * w + x;
            t0[idx] = sum0;
            t1[idx] = sum1;
            t2[idx] = sum2;
        }
    }

    // Pass 2: Horizontal 1D convolutions along rows
    for (int32_t y = 0; y < h; ++y) {
        const size_t row_start = static_cast<size_t>(y) * w;
        for (int32_t x = 0; x < w; ++x) {
            float sum_r1 = 0.0f;
            float sum_r2 = 0.0f;
            float sum_r3 = 0.0f;
            float sum_r4 = 0.0f;
            float sum_r5 = 0.0f;
            float sum_r6 = 0.0f;

            for (int32_t k = -r; k <= r; ++k) {
                const int32_t sx = clamp_coord(x + k, w);
                const size_t s_idx = row_start + sx;
                const int32_t f_idx = k + r;

                const float v0 = t0[s_idx];
                const float v1 = t1[s_idx];
                const float v2 = t2[s_idx];

                sum_r1 += f.a0[f_idx] * v0;
                sum_r2 += f.a1[f_idx] * v0;
                sum_r3 += f.a0[f_idx] * v1;
                sum_r4 += f.a2[f_idx] * v0;
                sum_r5 += f.a0[f_idx] * v2;
                sum_r6 += f.a1[f_idx] * v1;
            }

            const size_t idx = row_start + x;
            out.r1[idx] = sum_r1;
            out.r2[idx] = sum_r2;
            out.r3[idx] = sum_r3;
            out.r4[idx] = sum_r4;
            out.r5[idx] = sum_r5;
            out.r6[idx] = sum_r6;
        }
    }
}

// Separable box or Gaussian 2D blur for spatial neighborhood aggregation
void blur_field_separable(
    const std::vector<float>& src,
    std::vector<float>& dst,
    int32_t w,
    int32_t h,
    int32_t ksize,
    bool gaussian_window
) {
    dst.assign(src.size(), 0.0f);
    const int32_t r = std::max(1, ksize / 2);
    const int32_t full_k = 2 * r + 1;

    std::vector<float> kernel(full_k, 1.0f);
    if (gaussian_window) {
        const float sigma = static_cast<float>(r) * 0.5f;
        const float two_sq = 2.0f * sigma * sigma;
        float ksum = 0.0f;
        for (int32_t i = 0; i < full_k; ++i) {
            const float x = static_cast<float>(i - r);
            kernel[i] = std::exp(-(x * x) / two_sq);
            ksum += kernel[i];
        }
        for (int32_t i = 0; i < full_k; ++i) kernel[i] /= ksum;
    } else {
        const float inv_k = 1.0f / static_cast<float>(full_k);
        for (int32_t i = 0; i < full_k; ++i) kernel[i] = inv_k;
    }

    std::vector<float> temp(src.size(), 0.0f);

    // Horizontal pass
    for (int32_t y = 0; y < h; ++y) {
        const size_t row_start = static_cast<size_t>(y) * w;
        for (int32_t x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int32_t k = -r; k <= r; ++k) {
                const int32_t sx = clamp_coord(x + k, w);
                sum += kernel[k + r] * src[row_start + sx];
            }
            temp[row_start + x] = sum;
        }
    }

    // Vertical pass
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int32_t k = -r; k <= r; ++k) {
                const int32_t sy = clamp_coord(y + k, h);
                sum += kernel[k + r] * temp[static_cast<size_t>(sy) * w + x];
            }
            dst[static_cast<size_t>(y) * w + x] = sum;
        }
    }
}

// Bilinear interpolation of polynomial coefficients at continuous coordinate (px, py)
inline void sample_coeffs_bilinear(
    const PolyCoeffs& p,
    float px,
    float py,
    float& out_r2,
    float& out_r3,
    float& out_r4,
    float& out_r5,
    float& out_r6
) noexcept {
    const int32_t w = p.width;
    const int32_t h = p.height;

    const float cx = std::max(0.0f, std::min(px, static_cast<float>(w - 1)));
    const float cy = std::max(0.0f, std::min(py, static_cast<float>(h - 1)));

    const int32_t x0 = static_cast<int32_t>(cx);
    const int32_t y0 = static_cast<int32_t>(cy);
    const int32_t x1 = std::min(x0 + 1, w - 1);
    const int32_t y1 = std::min(y0 + 1, h - 1);

    const float fx = cx - static_cast<float>(x0);
    const float fy = cy - static_cast<float>(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const size_t i00 = static_cast<size_t>(y0) * w + x0;
    const size_t i10 = static_cast<size_t>(y0) * w + x1;
    const size_t i01 = static_cast<size_t>(y1) * w + x0;
    const size_t i11 = static_cast<size_t>(y1) * w + x1;

    out_r2 = w00 * p.r2[i00] + w10 * p.r2[i10] + w01 * p.r2[i01] + w11 * p.r2[i11];
    out_r3 = w00 * p.r3[i00] + w10 * p.r3[i10] + w01 * p.r3[i01] + w11 * p.r3[i11];
    out_r4 = w00 * p.r4[i00] + w10 * p.r4[i10] + w01 * p.r4[i01] + w11 * p.r4[i11];
    out_r5 = w00 * p.r5[i00] + w10 * p.r5[i10] + w01 * p.r5[i01] + w11 * p.r5[i11];
    out_r6 = w00 * p.r6[i00] + w10 * p.r6[i10] + w01 * p.r6[i01] + w11 * p.r6[i11];
}

// Downsamples an 8-bit image by 2x using 2x2 area box filter
std::vector<uint8_t> downsample_half(const uint8_t* src, int32_t w, int32_t h, int32_t& out_w, int32_t& out_h) {
    out_w = std::max(4, w / 2);
    out_h = std::max(4, h / 2);
    std::vector<uint8_t> dst(static_cast<size_t>(out_w) * out_h, 0);

    const float sx = static_cast<float>(w) / static_cast<float>(out_w);
    const float sy = static_cast<float>(h) / static_cast<float>(out_h);

    for (int32_t y = 0; y < out_h; ++y) {
        for (int32_t x = 0; x < out_w; ++x) {
            const int32_t src_x = std::min(static_cast<int32_t>(x * sx), w - 1);
            const int32_t src_y = std::min(static_cast<int32_t>(y * sy), h - 1);
            const int32_t src_x1 = std::min(src_x + 1, w - 1);
            const int32_t src_y1 = std::min(src_y + 1, h - 1);

            const uint32_t p00 = src[src_y * w + src_x];
            const uint32_t p10 = src[src_y * w + src_x1];
            const uint32_t p01 = src[src_y1 * w + src_x];
            const uint32_t p11 = src[src_y1 * w + src_x1];

            dst[y * out_w + x] = static_cast<uint8_t>((p00 + p10 + p01 + p11 + 2) >> 2);
        }
    }
    return dst;
}

// Bilinearly upsamples a displacement field (flow_u, flow_v) to a finer pyramid scale
void upsample_flow(
    const std::vector<float>& src_u,
    const std::vector<float>& src_v,
    int32_t sw, int32_t sh,
    std::vector<float>& dst_u,
    std::vector<float>& dst_v,
    int32_t dw, int32_t dh
) {
    dst_u.assign(static_cast<size_t>(dw) * dh, 0.0f);
    dst_v.assign(static_cast<size_t>(dw) * dh, 0.0f);

    const float scale_x = static_cast<float>(dw) / static_cast<float>(sw);
    const float scale_y = static_cast<float>(dh) / static_cast<float>(sh);
    const float inv_scale_x = static_cast<float>(sw) / static_cast<float>(dw);
    const float inv_scale_y = static_cast<float>(sh) / static_cast<float>(dh);

    for (int32_t y = 0; y < dh; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * inv_scale_y - 0.5f;
        const int32_t y0 = std::max(0, std::min(static_cast<int32_t>(std::floor(sy)), sh - 1));
        const int32_t y1 = std::min(y0 + 1, sh - 1);
        const float fy = std::max(0.0f, std::min(sy - static_cast<float>(y0), 1.0f));

        for (int32_t x = 0; x < dw; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * inv_scale_x - 0.5f;
            const int32_t x0 = std::max(0, std::min(static_cast<int32_t>(std::floor(sx)), sw - 1));
            const int32_t x1 = std::min(x0 + 1, sw - 1);
            const float fx = std::max(0.0f, std::min(sx - static_cast<float>(x0), 1.0f));

            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;

            const size_t i00 = static_cast<size_t>(y0) * sw + x0;
            const size_t i10 = static_cast<size_t>(y0) * sw + x1;
            const size_t i01 = static_cast<size_t>(y1) * sw + x0;
            const size_t i11 = static_cast<size_t>(y1) * sw + x1;

            const float val_u = w00 * src_u[i00] + w10 * src_u[i10] + w01 * src_u[i01] + w11 * src_u[i11];
            const float val_v = w00 * src_v[i00] + w10 * src_v[i10] + w01 * src_v[i01] + w11 * src_v[i11];

            const size_t d_idx = static_cast<size_t>(y) * dw + x;
            dst_u[d_idx] = val_u * scale_x;
            dst_v[d_idx] = val_v * scale_y;
        }
    }
}

} // namespace

DenseFlowResult FarnebackOpticalFlow::calc(
    const uint8_t* prev_img,
    const uint8_t* next_img,
    int32_t width,
    int32_t height,
    const FarnebackParams& params
) {
    DenseFlowResult result;
    if (!prev_img || !next_img || width <= 0 || height <= 0) {
        return result;
    }

    result.width = width;
    result.height = height;
    const size_t total_px = static_cast<size_t>(width) * height;
    result.flow_u.assign(total_px, 0.0f);
    result.flow_v.assign(total_px, 0.0f);
    result.confidence.assign(total_px, 0.0f);

    // Build multi-scale Gaussian pyramids
    const int32_t num_levels = std::max(1, params.levels);

    std::vector<std::vector<uint8_t>> pyr_prev(num_levels);
    std::vector<std::vector<uint8_t>> pyr_next(num_levels);
    std::vector<int32_t> pyr_w(num_levels);
    std::vector<int32_t> pyr_h(num_levels);

    pyr_w[0] = width;
    pyr_h[0] = height;
    pyr_prev[0].assign(prev_img, prev_img + total_px);
    pyr_next[0].assign(next_img, next_img + total_px);

    int32_t actual_levels = 1;
    for (int32_t l = 1; l < num_levels; ++l) {
        int32_t nw = 0, nh = 0;
        pyr_prev[l] = downsample_half(pyr_prev[l - 1].data(), pyr_w[l - 1], pyr_h[l - 1], nw, nh);
        pyr_next[l] = downsample_half(pyr_next[l - 1].data(), pyr_w[l - 1], pyr_h[l - 1], nw, nh);
        pyr_w[l] = nw;
        pyr_h[l] = nh;
        if (nw < 8 || nh < 8) {
            actual_levels = l + 1;
            break;
        }
        actual_levels = l + 1;
    }

    const PolyBasisFilters filters = compute_basis_filters(params.poly_n, params.poly_sigma);
    const bool is_gaussian_win = (params.flags & 1) != 0;

    std::vector<float> cur_flow_u;
    std::vector<float> cur_flow_v;

    // Coarse-to-fine pyramid loop
    for (int32_t l = actual_levels - 1; l >= 0; --l) {
        const int32_t lw = pyr_w[l];
        const int32_t lh = pyr_h[l];
        const size_t lsz = static_cast<size_t>(lw) * lh;

        if (cur_flow_u.empty()) {
            cur_flow_u.assign(lsz, 0.0f);
            cur_flow_v.assign(lsz, 0.0f);
        } else {
            // Upsample flow from level l + 1 to level l
            std::vector<float> up_u;
            std::vector<float> up_v;
            upsample_flow(
                cur_flow_u, cur_flow_v,
                pyr_w[l + 1], pyr_h[l + 1],
                up_u, up_v,
                lw, lh
            );
            cur_flow_u = std::move(up_u);
            cur_flow_v = std::move(up_v);
        }

        // Expand polynomials for both frames at current level
        PolyCoeffs poly1, poly2;
        expand_polynomials(pyr_prev[l].data(), lw, lh, filters, poly1);
        expand_polynomials(pyr_next[l].data(), lw, lh, filters, poly2);

        // Iterative refinement at current level
        const int32_t num_iters = std::max(1, params.iterations);
        for (int32_t iter = 0; iter < num_iters; ++iter) {
            std::vector<float> m11(lsz, 0.0f);
            std::vector<float> m12(lsz, 0.0f);
            std::vector<float> m22(lsz, 0.0f);
            std::vector<float> v1(lsz, 0.0f);
            std::vector<float> v2(lsz, 0.0f);

            for (int32_t y = 0; y < lh; ++y) {
                const size_t row_start = static_cast<size_t>(y) * lw;
                for (int32_t x = 0; x < lw; ++x) {
                    const size_t idx = row_start + x;
                    const float u = cur_flow_u[idx];
                    const float v = cur_flow_v[idx];

                    // Sample frame 2 at displaced position (x + u, y + v)
                    float r2_2 = 0.0f, r3_2 = 0.0f, r4_2 = 0.0f, r5_2 = 0.0f, r6_2 = 0.0f;
                    sample_coeffs_bilinear(poly2, static_cast<float>(x) + u, static_cast<float>(y) + v,
                                           r2_2, r3_2, r4_2, r5_2, r6_2);

                    const float r2_1 = poly1.r2[idx];
                    const float r3_1 = poly1.r3[idx];
                    const float r4_1 = poly1.r4[idx];
                    const float r5_1 = poly1.r5[idx];
                    const float r6_1 = poly1.r6[idx];

                    // Average A and delta b
                    const float a11 = 0.5f * (r4_1 + r4_2);
                    const float a22 = 0.5f * (r5_1 + r5_2);
                    const float a12 = 0.25f * (r6_1 + r6_2);

                    const float db1 = -0.5f * (r2_2 - r2_1) + (a11 * u + a12 * v);
                    const float db2 = -0.5f * (r3_2 - r3_1) + (a12 * u + a22 * v);

                    m11[idx] = a11 * a11 + a12 * a12;
                    m12[idx] = a12 * (a11 + a22);
                    m22[idx] = a12 * a12 + a22 * a22;

                    v1[idx] = a11 * db1 + a12 * db2;
                    v2[idx] = a12 * db1 + a22 * db2;
                }
            }

            // Spatial neighborhood smoothing
            std::vector<float> g11, g12, g22, h1, h2;
            blur_field_separable(m11, g11, lw, lh, params.winsize, is_gaussian_win);
            blur_field_separable(m12, g12, lw, lh, params.winsize, is_gaussian_win);
            blur_field_separable(m22, g22, lw, lh, params.winsize, is_gaussian_win);
            blur_field_separable(v1, h1, lw, lh, params.winsize, is_gaussian_win);
            blur_field_separable(v2, h2, lw, lh, params.winsize, is_gaussian_win);

            // Solve 2x2 linear system at each pixel
            for (size_t i = 0; i < lsz; ++i) {
                const float a = g11[i];
                const float b = g12[i];
                const float c = g22[i];
                const float det = a * c - b * b;

                if (det > 1e-5f) {
                    const float inv_det = 1.0f / det;
                    const float new_u = (c * h1[i] - b * h2[i]) * inv_det;
                    const float new_v = (-b * h1[i] + a * h2[i]) * inv_det;

                    // Damped update to prevent overshoot
                    cur_flow_u[i] = 0.7f * new_u + 0.3f * cur_flow_u[i];
                    cur_flow_v[i] = 0.7f * new_v + 0.3f * cur_flow_v[i];

                    if (l == 0 && iter == num_iters - 1) {
                        const float trace = a + c;
                        const float diff = a - c;
                        const float disc = std::sqrt(std::max(0.0f, diff * diff + 4.0f * b * b));
                        const float lambda_min = 0.5f * (trace - disc);
                        result.confidence[i] = std::min(1.0f, std::max(0.0f, lambda_min / (lambda_min + 0.1f)));
                    }
                } else {
                    if (l == 0 && iter == num_iters - 1) {
                        result.confidence[i] = 0.0f;
                    }
                }
            }
        }
    }

    result.flow_u = std::move(cur_flow_u);
    result.flow_v = std::move(cur_flow_v);
    return result;
}

DenseFlowResult FarnebackOpticalFlow::calc(
    ImageView<const uint8_t> prev,
    ImageView<const uint8_t> next,
    const FarnebackParams& params,
    ScratchArena& /*arena*/
) {
    if (prev.empty() || next.empty() || prev.width != next.width || prev.height != next.height) {
        return DenseFlowResult{};
    }
    return calc(prev.data, next.data, prev.width, prev.height, params);
}

} // namespace stv::cv
