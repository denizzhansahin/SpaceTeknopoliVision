#pragma once

#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/geometry3d/se3.hpp"
#include <array>
#include <cmath>
#include <algorithm>

namespace stv::geometry3d {

/**
 * @brief Output result of two-view 3D point triangulation.
 */
struct TriangulationResult {
    float point_3d[3]{0.0f, 0.0f, 0.0f};
    float reproj_err1{0.0f};
    float reproj_err2{0.0f};
    bool cheirality_passed{false};
};

/**
 * @brief Linear Direct Linear Transform (DLT) triangulation with cheirality verification.
 */
class Triangulation {
public:
    /**
     * @brief Triangulates 3D world coordinates from two camera observation pixels.
     * @param p1 Pixel (u1, v1) in camera 1.
     * @param p2 Pixel (u2, v2) in camera 2.
     * @param K1 Intrinsics of camera 1.
     * @param T1 Pose of camera 1 (T_c1_w).
     * @param K2 Intrinsics of camera 2.
     * @param T2 Pose of camera 2 (T_c2_w).
     */
    static TriangulationResult triangulate_dlt(
        const float p1[2],
        const float p2[2],
        const PinholeIntrinsics& K1,
        const SE3& T1,
        const PinholeIntrinsics& K2,
        const SE3& T2
    ) noexcept {
        TriangulationResult res;
        if (!p1 || !p2) return res;

        // Compute 3x4 projection matrices P = K * [R | t]
        auto mult_kp = [](const PinholeIntrinsics& K, const SE3& T, double P[12]) {
            const auto k_mat = K.matrix_k();
            // [R | t] is 3x4
            double Rt[12] = {
                T.R[0], T.R[1], T.R[2], T.t[0],
                T.R[3], T.R[4], T.R[5], T.t[1],
                T.R[6], T.R[7], T.R[8], T.t[2]
            };
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    P[r * 4 + c] = k_mat[r * 3 + 0] * Rt[0 * 4 + c] +
                                  k_mat[r * 3 + 1] * Rt[1 * 4 + c] +
                                  k_mat[r * 3 + 2] * Rt[2 * 4 + c];
                }
            }
        };

        double P1[12], P2[12];
        mult_kp(K1, T1, P1);
        mult_kp(K2, T2, P2);

        // Build 4x3 linear system B * X = c:
        // row 0: u1 * P1[2] - P1[0] = -(u1 * P1[2][3] - P1[0][3])
        // row 1: v1 * P1[2] - P1[1] = -(v1 * P1[2][3] - P1[1][3])
        // row 2: u2 * P2[2] - P2[0] = -(u2 * P2[2][3] - P2[0][3])
        // row 3: v2 * P2[2] - P2[1] = -(v2 * P2[2][3] - P2[1][3])
        double B[4][3];
        double c[4];

        // Cam 1
        B[0][0] = p1[0] * P1[2 * 4 + 0] - P1[0 * 4 + 0];
        B[0][1] = p1[0] * P1[2 * 4 + 1] - P1[0 * 4 + 1];
        B[0][2] = p1[0] * P1[2 * 4 + 2] - P1[0 * 4 + 2];
        c[0]    = P1[0 * 4 + 3] - p1[0] * P1[2 * 4 + 3];

        B[1][0] = p1[1] * P1[2 * 4 + 0] - P1[1 * 4 + 0];
        B[1][1] = p1[1] * P1[2 * 4 + 1] - P1[1 * 4 + 1];
        B[1][2] = p1[1] * P1[2 * 4 + 2] - P1[1 * 4 + 2];
        c[1]    = P1[1 * 4 + 3] - p1[1] * P1[2 * 4 + 3];

        // Cam 2
        B[2][0] = p2[0] * P2[2 * 4 + 0] - P2[0 * 4 + 0];
        B[2][1] = p2[0] * P2[2 * 4 + 1] - P2[0 * 4 + 1];
        B[2][2] = p2[0] * P2[2 * 4 + 2] - P2[0 * 4 + 2];
        c[2]    = P2[0 * 4 + 3] - p2[0] * P2[2 * 4 + 3];

        B[3][0] = p2[1] * P2[2 * 4 + 0] - P2[1 * 4 + 0];
        B[3][1] = p2[1] * P2[2 * 4 + 1] - P2[1 * 4 + 1];
        B[3][2] = p2[1] * P2[2 * 4 + 2] - P2[1 * 4 + 2];
        c[3]    = P2[1 * 4 + 3] - p2[1] * P2[2 * 4 + 3];

        // Normal equations: M = B^T * B (3x3), b_rhs = B^T * c (3x1)
        double M[9] = {0.0};
        double b_rhs[3] = {0.0};

        for (int r = 0; r < 4; ++r) {
            for (int j = 0; j < 3; ++j) {
                b_rhs[j] += B[r][j] * c[r];
                for (int k = 0; k < 3; ++k) {
                    M[j * 3 + k] += B[r][j] * B[r][k];
                }
            }
        }

        // Exact analytical 3x3 matrix inverse
        double det = M[0] * (M[4] * M[8] - M[5] * M[7]) -
                     M[1] * (M[3] * M[8] - M[5] * M[6]) +
                     M[2] * (M[3] * M[7] - M[4] * M[6]);

        if (std::abs(det) < 1e-12) {
            return res; // Degenerate geometry (rays parallel or collinear)
        }

        double invdet = 1.0 / det;
        double invM[9];
        invM[0] =  (M[4] * M[8] - M[5] * M[7]) * invdet;
        invM[1] = -(M[1] * M[8] - M[2] * M[7]) * invdet;
        invM[2] =  (M[1] * M[5] - M[2] * M[4]) * invdet;
        invM[3] = -(M[3] * M[8] - M[5] * M[6]) * invdet;
        invM[4] =  (M[0] * M[8] - M[2] * M[6]) * invdet;
        invM[5] = -(M[0] * M[5] - M[2] * M[3]) * invdet;
        invM[6] =  (M[3] * M[7] - M[4] * M[6]) * invdet;
        invM[7] = -(M[0] * M[7] - M[1] * M[6]) * invdet;
        invM[8] =  (M[0] * M[4] - M[1] * M[3]) * invdet;

        res.point_3d[0] = static_cast<float>(invM[0] * b_rhs[0] + invM[1] * b_rhs[1] + invM[2] * b_rhs[2]);
        res.point_3d[1] = static_cast<float>(invM[3] * b_rhs[0] + invM[4] * b_rhs[1] + invM[5] * b_rhs[2]);
        res.point_3d[2] = static_cast<float>(invM[6] * b_rhs[0] + invM[7] * b_rhs[1] + invM[8] * b_rhs[2]);

        // Cheirality verification: point must have positive depth (Z > 0) in both camera coordinate systems
        float pt_cam1[3], pt_cam2[3];
        T1.transform_point(res.point_3d, pt_cam1);
        T2.transform_point(res.point_3d, pt_cam2);

        if (pt_cam1[2] > 1e-4f && pt_cam2[2] > 1e-4f) {
            res.cheirality_passed = true;
        } else {
            res.cheirality_passed = false;
        }

        // Compute reprojection errors
        float proj1[2], proj2[2];
        if (K1.project(pt_cam1, proj1)) {
            float du = proj1[0] - p1[0];
            float dv = proj1[1] - p1[1];
            res.reproj_err1 = std::sqrt(du * du + dv * dv);
        } else {
            res.reproj_err1 = 1e6f;
        }

        if (K2.project(pt_cam2, proj2)) {
            float du = proj2[0] - p2[0];
            float dv = proj2[1] - p2[1];
            res.reproj_err2 = std::sqrt(du * du + dv * dv);
        } else {
            res.reproj_err2 = 1e6f;
        }

        return res;
    }
};

} // namespace stv::geometry3d
