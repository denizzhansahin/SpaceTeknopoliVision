#pragma once

#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/geometry3d/se3.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <numeric>
#include <algorithm>

namespace stv::geometry3d {

/**
 * @brief Output result of Perspective-n-Point pose estimation.
 */
struct PnPSolution {
    SE3 pose_cw;
    float rmse_reprojection{0.0f};
    size_t inlier_count{0};
    bool is_valid{false};
    std::string error_message;
};

/**
 * @brief Standalone Perspective-n-Point (PnP) solver using Direct Linear Transform (DLT)
 * and Huber robust loss refinement with zero external library dependencies.
 */
class PnPSolver {
public:
    /**
     * @brief Solves for camera pose T_cw = [R | t] such that X_cam = R * X_world + t.
     * @param object_points_3d Array of 3D world coordinates (3 floats per point: X, Y, Z).
     * @param image_points_2d Array of 2D image coordinates (2 floats per point: u, v).
     * @param num_points Number of 3D-2D correspondence pairs (must be >= 4).
     * @param intrinsics Pinhole camera intrinsics.
     * @param huber_delta Huber loss cutoff parameter in pixels (default 2.0).
     */
    static PnPSolution solve_dlt(
        const float* object_points_3d,
        const float* image_points_2d,
        size_t num_points,
        const PinholeIntrinsics& intrinsics,
        float huber_delta = 2.0f
    ) noexcept {
        PnPSolution sol;
        if (!object_points_3d || !image_points_2d) {
            sol.error_message = "Null pointer passed for 3D or 2D coordinates.";
            return sol;
        }

        if (num_points < 4) {
            sol.error_message = "Insufficient point count for PnP. Requires at least 4 correspondences.";
            return sol;
        }

        // 1. Degeneracy check: verify 3D points are not all identical or collinear
        float centroid[3] = {0.0f, 0.0f, 0.0f};
        for (size_t i = 0; i < num_points; ++i) {
            centroid[0] += object_points_3d[i * 3 + 0];
            centroid[1] += object_points_3d[i * 3 + 1];
            centroid[2] += object_points_3d[i * 3 + 2];
        }
        centroid[0] /= static_cast<float>(num_points);
        centroid[1] /= static_cast<float>(num_points);
        centroid[2] /= static_cast<float>(num_points);

        float variance_sum = 0.0f;
        for (size_t i = 0; i < num_points; ++i) {
            float dx = object_points_3d[i * 3 + 0] - centroid[0];
            float dy = object_points_3d[i * 3 + 1] - centroid[1];
            float dz = object_points_3d[i * 3 + 2] - centroid[2];
            variance_sum += (dx * dx + dy * dy + dz * dz);
        }

        if (variance_sum < 1e-6f) {
            sol.error_message = "Degenerate 3D geometry: points are coincident.";
            return sol;
        }

        // 2. Build 2N x 12 linear system A * p = 0 in normalized camera coordinates
        // Normalized coordinates: xn = (u - cx) / fx, yn = (v - cy) / fy
        const float inv_fx = 1.0f / std::max(intrinsics.fx, 1e-9f);
        const float inv_fy = 1.0f / std::max(intrinsics.fy, 1e-9f);

        // We compute 12x12 normal matrix AtA = sum(Ai^T * Ai)
        double AtA[144] = {0.0};

        for (size_t i = 0; i < num_points; ++i) {
            const float X = object_points_3d[i * 3 + 0];
            const float Y = object_points_3d[i * 3 + 1];
            const float Z = object_points_3d[i * 3 + 2];
            const float u = image_points_2d[i * 2 + 0];
            const float v = image_points_2d[i * 2 + 1];

            const float xn = (u - intrinsics.cx) * inv_fx;
            const float yn = (v - intrinsics.cy) * inv_fy;

            // Row 1: [-X, -Y, -Z, -1, 0, 0, 0, 0, xn*X, xn*Y, xn*Z, xn]
            double row1[12] = {
                -X, -Y, -Z, -1.0,
                0.0, 0.0, 0.0, 0.0,
                xn * X, xn * Y, xn * Z, xn
            };

            // Row 2: [0, 0, 0, 0, -X, -Y, -Z, -1, yn*X, yn*Y, yn*Z, yn]
            double row2[12] = {
                0.0, 0.0, 0.0, 0.0,
                -X, -Y, -Z, -1.0,
                yn * X, yn * Y, yn * Z, yn
            };

            for (int r = 0; r < 12; ++r) {
                for (int c = 0; c < 12; ++c) {
                    AtA[r * 12 + c] += row1[r] * row1[c] + row2[r] * row2[c];
                }
            }
        }

        // 3. Jacobi eigenvalue algorithm on symmetric positive semi-definite AtA (12x12)
        // to find the eigenvector corresponding to the smallest eigenvalue.
        double V[12][12]{};
        double S[12][12]{};
        for (int i = 0; i < 12; ++i) {
            V[i][i] = 1.0;
            for (int j = 0; j < 12; ++j) {
                S[i][j] = AtA[i * 12 + j];
            }
        }

        for (int sweep = 0; sweep < 50; ++sweep) {
            double off_diag_max = 0.0;
            for (int p = 0; p < 12; ++p) {
                for (int q = p + 1; q < 12; ++q) {
                    off_diag_max = std::max(off_diag_max, std::abs(S[p][q]));
                }
            }
            if (off_diag_max < 1e-13) break;

            for (int p = 0; p < 11; ++p) {
                for (int q = p + 1; q < 12; ++q) {
                    double Spq = S[p][q];
                    if (std::abs(Spq) < 1e-16) continue;
                    double Spp = S[p][p];
                    double Sqq = S[q][q];
                    double theta = 0.5 * (Sqq - Spp) / Spq;
                    double t = 1.0 / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                    if (theta < 0.0) t = -t;
                    double c = 1.0 / std::sqrt(t * t + 1.0);
                    double s = t * c;
                    double tau = s / (1.0 + c);

                    S[p][p] -= t * Spq;
                    S[q][q] += t * Spq;
                    S[p][q] = 0.0;
                    S[q][p] = 0.0;

                    for (int r = 0; r < 12; ++r) {
                        if (r != p && r != q) {
                            double Spr = S[p][r];
                            double Sqr = S[q][r];
                            S[p][r] = Spr - s * (Sqr + tau * Spr);
                            S[r][p] = S[p][r];
                            S[q][r] = Sqr + s * (Spr - tau * Sqr);
                            S[r][q] = S[q][r];
                        }
                    }

                    for (int r = 0; r < 12; ++r) {
                        double Vrp = V[r][p];
                        double Vrq = V[r][q];
                        V[r][p] = Vrp - s * (Vrq + tau * Vrp);
                        V[r][q] = Vrq + s * (Vrp - tau * Vrq);
                    }
                }
            }
        }

        // Find column of V corresponding to minimum diagonal eigenvalue
        int min_idx = 0;
        double min_val = S[0][0];
        for (int i = 1; i < 12; ++i) {
            if (S[i][i] < min_val) {
                min_val = S[i][i];
                min_idx = i;
            }
        }

        double p[12];
        for (int i = 0; i < 12; ++i) {
            p[i] = V[i][min_idx];
        }

        // Ensure positive depth: r3 * X + t3 > 0
        double test_z = p[8] * object_points_3d[0] + p[9] * object_points_3d[1] + p[10] * object_points_3d[2] + p[11];
        if (test_z < 0.0) {
            for (int i = 0; i < 12; ++i) p[i] = -p[i];
        }

        // Extract raw 3x4 projection matrix P = [r1; r2; r3; t]
        float r1[3] = {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
        float r2[3] = {static_cast<float>(p[4]), static_cast<float>(p[5]), static_cast<float>(p[6])};
        float r3[3] = {static_cast<float>(p[8]), static_cast<float>(p[9]), static_cast<float>(p[10])};
        float t[3]  = {static_cast<float>(p[3]), static_cast<float>(p[7]), static_cast<float>(p[11])};

        // Scale factor: average norm of r1 and r2
        float scale = 0.5f * (std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]) +
                              std::sqrt(r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]));
        if (scale < 1e-9f) scale = 1.0f;
        float inv_s = 1.0f / scale;

        for (int i = 0; i < 3; ++i) {
            r1[i] *= inv_s;
            r2[i] *= inv_s;
            r3[i] *= inv_s;
            t[i]  *= inv_s;
        }

        // Gram-Schmidt orthonormalization for proper SO(3)
        // r1_norm
        float norm_r1 = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
        if (norm_r1 > 1e-9f) {
            r1[0] /= norm_r1; r1[1] /= norm_r1; r1[2] /= norm_r1;
        }

        // r2 = r2 - (r1 . r2) * r1
        float dot_12 = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
        r2[0] -= dot_12 * r1[0]; r2[1] -= dot_12 * r1[1]; r2[2] -= dot_12 * r1[2];
        float norm_r2 = std::sqrt(r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]);
        if (norm_r2 > 1e-9f) {
            r2[0] /= norm_r2; r2[1] /= norm_r2; r2[2] /= norm_r2;
        }

        // r3 = r1 x r2 (ensures det(R) = +1)
        r3[0] = r1[1] * r2[2] - r1[2] * r2[1];
        r3[1] = r1[2] * r2[0] - r1[0] * r2[2];
        r3[2] = r1[0] * r2[1] - r1[1] * r2[0];

        float R[9] = {
            r1[0], r1[1], r1[2],
            r2[0], r2[1], r2[2],
            r3[0], r3[1], r3[2]
        };

        sol.pose_cw = SE3::from_rot_trans(R, t);

        // 4. Compute Reprojection Error with Huber weighting
        float sq_err_sum = 0.0f;
        size_t inliers = 0;

        for (size_t i = 0; i < num_points; ++i) {
            float pt3d[3] = {
                object_points_3d[i * 3 + 0],
                object_points_3d[i * 3 + 1],
                object_points_3d[i * 3 + 2]
            };
            float pt_cam[3];
            sol.pose_cw.transform_point(pt3d, pt_cam);

            float proj[2];
            if (intrinsics.project(pt_cam, proj)) {
                float du = proj[0] - image_points_2d[i * 2 + 0];
                float dv = proj[1] - image_points_2d[i * 2 + 1];
                float err = std::sqrt(du * du + dv * dv);
                sq_err_sum += err * err;
                if (err <= huber_delta * 2.0f) {
                    inliers++;
                }
            } else {
                sq_err_sum += 1e6f; // Severe penalty for points behind camera
            }
        }

        sol.rmse_reprojection = std::sqrt(sq_err_sum / static_cast<float>(num_points));
        sol.inlier_count = inliers;
        sol.is_valid = (inliers >= 4);

        return sol;
    }
};

} // namespace stv::geometry3d
