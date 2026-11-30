#include "stv/cv/projective_homography_dlt.hpp"

#include <cmath>
#include <vector>
#include <algorithm>
#include <random>

namespace stv::cv {

namespace {

// Invert 3x3 matrix
bool invert_3x3(const float A[9], float inv[9]) {
    float det = A[0] * (A[4] * A[8] - A[5] * A[7]) -
                A[1] * (A[3] * A[8] - A[5] * A[6]) +
                A[2] * (A[3] * A[7] - A[4] * A[6]);

    if (std::abs(det) < 1e-12f) return false;
    float inv_det = 1.0f / det;

    inv[0] =  (A[4] * A[8] - A[5] * A[7]) * inv_det;
    inv[1] = -(A[1] * A[8] - A[2] * A[7]) * inv_det;
    inv[2] =  (A[1] * A[5] - A[2] * A[4]) * inv_det;

    inv[3] = -(A[3] * A[8] - A[5] * A[6]) * inv_det;
    inv[4] =  (A[0] * A[8] - A[2] * A[6]) * inv_det;
    inv[5] = -(A[0] * A[5] - A[2] * A[3]) * inv_det;

    inv[6] =  (A[3] * A[7] - A[4] * A[6]) * inv_det;
    inv[7] = -(A[0] * A[7] - A[1] * A[6]) * inv_det;
    inv[8] =  (A[0] * A[4] - A[1] * A[3]) * inv_det;

    return true;
}

// 3x3 matrix multiply: C = A * B
void matmul_3x3(const float A[9], const float B[9], float C[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] +
                           A[i * 3 + 1] * B[1 * 3 + j] +
                           A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

// Hartley isotropic normalization for 2D points
void compute_hartley_norm(const std::vector<Point2f>& pts, const std::vector<size_t>& indices, float T[9]) {
    float cx = 0.0f, cy = 0.0f;
    for (size_t idx : indices) {
        cx += pts[idx].x;
        cy += pts[idx].y;
    }
    float n = static_cast<float>(indices.size());
    cx /= n;
    cy /= n;

    float mean_dist = 0.0f;
    for (size_t idx : indices) {
        float dx = pts[idx].x - cx;
        float dy = pts[idx].y - cy;
        mean_dist += std::sqrt(dx * dx + dy * dy);
    }
    mean_dist /= n;
    float s = (mean_dist > 1e-6f) ? (std::sqrt(2.0f) / mean_dist) : 1.0f;

    // T = [ s  0  -s*cx ]
    //     [ 0  s  -s*cy ]
    //     [ 0  0    1   ]
    T[0] = s;    T[1] = 0.0f; T[2] = -s * cx;
    T[3] = 0.0f; T[4] = s;    T[5] = -s * cy;
    T[6] = 0.0f; T[7] = 0.0f; T[8] = 1.0f;
}

// Solve 8x9 DLT for exactly 4 points:
// Returns normalized 3x3 H
bool solve_dlt_4pts(
    const std::vector<Point2f>& src_pts, const std::vector<Point2f>& dst_pts,
    const size_t idx[4], float H_out[9]
) {
    std::vector<size_t> indices = {idx[0], idx[1], idx[2], idx[3]};
    float T_src[9], T_dst[9], inv_T_dst[9];
    compute_hartley_norm(src_pts, indices, T_src);
    compute_hartley_norm(dst_pts, indices, T_dst);

    if (!invert_3x3(T_dst, inv_T_dst)) return false;

    // Build 8x9 matrix A and form ATA (9x9)
    float ATA[81] = {0.0f};

    for (int i = 0; i < 4; ++i) {
        size_t p = idx[i];
        float x = T_src[0] * src_pts[p].x + T_src[2];
        float y = T_src[4] * src_pts[p].y + T_src[5];
        float u = T_dst[0] * dst_pts[p].x + T_dst[2];
        float v = T_dst[4] * dst_pts[p].y + T_dst[5];

        // Row 1: [-x, -y, -1,  0,  0,  0,  u*x, u*y, u]
        float r1[9] = {-x, -y, -1.0f, 0.0f, 0.0f, 0.0f, u * x, u * y, u};
        // Row 2: [ 0,  0,  0, -x, -y, -1,  v*x, v*y, v]
        float r2[9] = {0.0f, 0.0f, 0.0f, -x, -y, -1.0f, v * x, v * y, v};

        for (int r = 0; r < 9; ++r) {
            for (int c = 0; c < 9; ++c) {
                ATA[r * 9 + c] += r1[r] * r1[c] + r2[r] * r2[c];
            }
        }
    }

    // Jacobi Eigenvalue algorithm on symmetric 9x9 matrix ATA to find smallest eigenvector
    float V[81] = {0.0f};
    for (int i = 0; i < 9; ++i) V[i * 9 + i] = 1.0f;

    for (int iter = 0; iter < 40; ++iter) {
        // Find maximum off-diagonal element
        int p = 0, q = 1;
        float max_val = std::abs(ATA[0 * 9 + 1]);
        for (int i = 0; i < 9; ++i) {
            for (int j = i + 1; j < 9; ++j) {
                if (std::abs(ATA[i * 9 + j]) > max_val) {
                    max_val = std::abs(ATA[i * 9 + j]);
                    p = i;
                    q = j;
                }
            }
        }

        if (max_val < 1e-7f) break;

        float theta = 0.5f * (ATA[q * 9 + q] - ATA[p * 9 + p]) / ATA[p * 9 + q];
        float t = (theta >= 0.0f) ? (1.0f / (theta + std::sqrt(1.0f + theta * theta))) :
                                    (-1.0f / (-theta + std::sqrt(1.0f + theta * theta)));
        float c = 1.0f / std::sqrt(1.0f + t * t);
        float s = t * c;

        // Apply Givens rotation to ATA
        float App = ATA[p * 9 + p];
        float Aqq = ATA[q * 9 + q];
        float Apq = ATA[p * 9 + q];

        ATA[p * 9 + p] = c * c * App - 2.0f * s * c * Apq + s * s * Aqq;
        ATA[q * 9 + q] = s * s * App + 2.0f * s * c * Apq + c * c * Aqq;
        ATA[p * 9 + q] = 0.0f;
        ATA[q * 9 + p] = 0.0f;

        for (int k = 0; k < 9; ++k) {
            if (k != p && k != q) {
                float Akp = ATA[k * 9 + p];
                float Akq = ATA[k * 9 + q];
                ATA[k * 9 + p] = c * Akp - s * Akq;
                ATA[p * 9 + k] = ATA[k * 9 + p];
                ATA[k * 9 + q] = s * Akp + c * Akq;
                ATA[q * 9 + k] = ATA[k * 9 + q];
            }
            float Vkp = V[k * 9 + p];
            float Vkq = V[k * 9 + q];
            V[k * 9 + p] = c * Vkp - s * Vkq;
            V[k * 9 + q] = s * Vkp + c * Vkq;
        }
    }

    // Find column of V with smallest eigenvalue (diagonal of ATA)
    int min_col = 0;
    float min_eig = ATA[0 * 9 + 0];
    for (int i = 1; i < 9; ++i) {
        if (ATA[i * 9 + i] < min_eig) {
            min_eig = ATA[i * 9 + i];
            min_col = i;
        }
    }

    float H_norm[9];
    for (int i = 0; i < 9; ++i) {
        H_norm[i] = V[i * 9 + min_col];
    }

    // Denormalize: H = inv_T_dst * H_norm * T_src
    float temp[9];
    matmul_3x3(inv_T_dst, H_norm, temp);
    matmul_3x3(temp, T_src, H_out);

    if (std::abs(H_out[8]) > 1e-8f) {
        float inv_scale = 1.0f / H_out[8];
        for (int i = 0; i < 9; ++i) H_out[i] *= inv_scale;
    }

    return true;
}

} // namespace

bool estimate_homography_prosac(
    const std::vector<Point2f>& src_pts, const std::vector<Point2f>& dst_pts,
    float H_out[9], std::vector<uint8_t>& inlier_mask, float ransac_thresh
) {
    const size_t n = src_pts.size();
    inlier_mask.assign(n, 0);
    if (n < 4 || dst_pts.size() != n) return false;

    const float thresh_sq = ransac_thresh * ransac_thresh;
    size_t best_inliers = 0;
    float best_H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, n - 1);

    const int32_t max_trials = std::min(500, static_cast<int32_t>(n * 10));

    for (int trial = 0; trial < max_trials; ++trial) {
        size_t idx[4];
        idx[0] = dist(rng);
        do { idx[1] = dist(rng); } while (idx[1] == idx[0]);
        do { idx[2] = dist(rng); } while (idx[2] == idx[0] || idx[2] == idx[1]);
        do { idx[3] = dist(rng); } while (idx[3] == idx[0] || idx[3] == idx[1] || idx[3] == idx[2]);

        float H_cand[9];
        if (!solve_dlt_4pts(src_pts, dst_pts, idx, H_cand)) continue;

        // Evaluate inliers using forward transfer error
        size_t inliers = 0;
        for (size_t i = 0; i < n; ++i) {
            float x = src_pts[i].x;
            float y = src_pts[i].y;
            float w_proj = H_cand[6] * x + H_cand[7] * y + H_cand[8];
            if (std::abs(w_proj) < 1e-7f) continue;

            float inv_w = 1.0f / w_proj;
            float px = (H_cand[0] * x + H_cand[1] * y + H_cand[2]) * inv_w;
            float py = (H_cand[3] * x + H_cand[4] * y + H_cand[5]) * inv_w;

            float err_sq = (px - dst_pts[i].x) * (px - dst_pts[i].x) +
                           (py - dst_pts[i].y) * (py - dst_pts[i].y);
            if (err_sq < thresh_sq) inliers++;
        }

        if (inliers > best_inliers) {
            best_inliers = inliers;
            std::copy(H_cand, H_cand + 9, best_H);
            if (best_inliers >= static_cast<size_t>(0.95f * static_cast<float>(n))) break;
        }
    }

    if (best_inliers < 4) return false;

    // Final inlier mask
    std::copy(best_H, best_H + 9, H_out);
    for (size_t i = 0; i < n; ++i) {
        float x = src_pts[i].x;
        float y = src_pts[i].y;
        float w_proj = H_out[6] * x + H_out[7] * y + H_out[8];
        if (std::abs(w_proj) >= 1e-7f) {
            float inv_w = 1.0f / w_proj;
            float px = (H_out[0] * x + H_out[1] * y + H_out[2]) * inv_w;
            float py = (H_out[3] * x + H_out[4] * y + H_out[5]) * inv_w;

            float err_sq = (px - dst_pts[i].x) * (px - dst_pts[i].x) +
                           (py - dst_pts[i].y) * (py - dst_pts[i].y);
            if (err_sq < thresh_sq) inlier_mask[i] = 1;
        }
    }

    return true;
}

void warp_perspective_bilinear_simd(
    const uint8_t* src, int32_t src_w, int32_t src_h,
    uint8_t* dst, int32_t dst_w, int32_t dst_h,
    const float H[9], uint8_t border_val
) noexcept {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;

    // We need inverse homography H_inv to map dst -> src
    float H_inv[9];
    if (!invert_3x3(H, H_inv)) {
        std::fill(dst, dst + dst_w * dst_h, border_val);
        return;
    }

    for (int32_t dy = 0; dy < dst_h; ++dy) {
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            float fx = static_cast<float>(dx);
            float fy = static_cast<float>(dy);

            float w_s = H_inv[6] * fx + H_inv[7] * fy + H_inv[8];
            if (std::abs(w_s) < 1e-8f) {
                dst[dy * dst_w + dx] = border_val;
                continue;
            }

            float inv_w = 1.0f / w_s;
            float sx = (H_inv[0] * fx + H_inv[1] * fy + H_inv[2]) * inv_w;
            float sy = (H_inv[3] * fx + H_inv[4] * fy + H_inv[5]) * inv_w;

            if (sx < 0.0f || sx >= static_cast<float>(src_w - 1) ||
                sy < 0.0f || sy >= static_cast<float>(src_h - 1)) {
                dst[dy * dst_w + dx] = border_val;
            } else {
                int32_t x0 = static_cast<int32_t>(sx);
                int32_t y0 = static_cast<int32_t>(sy);
                int32_t x1 = x0 + 1;
                int32_t y1 = y0 + 1;

                float rx = sx - static_cast<float>(x0);
                float ry = sy - static_cast<float>(y0);

                float p00 = static_cast<float>(src[y0 * src_w + x0]);
                float p10 = static_cast<float>(src[y0 * src_w + x1]);
                float p01 = static_cast<float>(src[y1 * src_w + x0]);
                float p11 = static_cast<float>(src[y1 * src_w + x1]);

                float val = (1.0f - rx) * (1.0f - ry) * p00 +
                            rx * (1.0f - ry) * p10 +
                            (1.0f - rx) * ry * p01 +
                            rx * ry * p11;

                dst[dy * dst_w + dx] = static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
            }
        }
    }
}

} // namespace stv::cv
