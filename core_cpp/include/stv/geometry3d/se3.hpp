#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <algorithm>

namespace stv::geometry3d {

/**
 * @brief Represents a rigid body 3D transformation T = [R | t] in SE(3).
 * R is a 3x3 rotation matrix in SO(3), t is a 3D translation vector.
 */
struct SE3 {
    std::array<float, 9> R{
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };
    std::array<float, 3> t{0.0f, 0.0f, 0.0f};

    static SE3 identity() noexcept {
        return SE3{};
    }

    static SE3 from_rot_trans(const float in_R[9], const float in_t[3]) noexcept {
        SE3 pose;
        for (size_t i = 0; i < 9; ++i) pose.R[i] = in_R[i];
        for (size_t i = 0; i < 3; ++i) pose.t[i] = in_t[i];
        return pose;
    }

    static SE3 from_quaternion_trans(float qw, float qx, float qy, float qz, const float in_t[3]) noexcept {
        // Normalize quaternion
        float norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (norm > 1e-9f) {
            float inv = 1.0f / norm;
            qw *= inv; qx *= inv; qy *= inv; qz *= inv;
        }

        SE3 pose;
        pose.R[0] = 1.0f - 2.0f * (qy * qy + qz * qz);
        pose.R[1] = 2.0f * (qx * qy - qz * qw);
        pose.R[2] = 2.0f * (qx * qz + qy * qw);

        pose.R[3] = 2.0f * (qx * qy + qz * qw);
        pose.R[4] = 1.0f - 2.0f * (qx * qx + qz * qz);
        pose.R[5] = 2.0f * (qy * qz - qx * qw);

        pose.R[6] = 2.0f * (qx * qz - qy * qw);
        pose.R[7] = 2.0f * (qy * qz + qx * qw);
        pose.R[8] = 1.0f - 2.0f * (qx * qx + qy * qy);

        if (in_t) {
            pose.t[0] = in_t[0];
            pose.t[1] = in_t[1];
            pose.t[2] = in_t[2];
        }
        return pose;
    }

    /**
     * @brief Transforms point from source frame to target frame: X' = R * X + t.
     */
    void transform_point(const float in_pt[3], float out_pt[3]) const noexcept {
        if (!in_pt || !out_pt) return;
        const float x = in_pt[0], y = in_pt[1], z = in_pt[2];
        out_pt[0] = R[0] * x + R[1] * y + R[2] * z + t[0];
        out_pt[1] = R[3] * x + R[4] * y + R[5] * z + t[1];
        out_pt[2] = R[6] * x + R[7] * y + R[8] * z + t[2];
    }

    /**
     * @brief Computes inverse transformation: T^-1 = [R^T | -R^T * t].
     */
    [[nodiscard]] SE3 inverse() const noexcept {
        SE3 inv;
        // Transpose rotation matrix
        inv.R[0] = R[0]; inv.R[1] = R[3]; inv.R[2] = R[6];
        inv.R[3] = R[1]; inv.R[4] = R[4]; inv.R[5] = R[7];
        inv.R[6] = R[2]; inv.R[7] = R[5]; inv.R[8] = R[8];

        // -R^T * t
        inv.t[0] = -(inv.R[0] * t[0] + inv.R[1] * t[1] + inv.R[2] * t[2]);
        inv.t[1] = -(inv.R[3] * t[0] + inv.R[4] * t[1] + inv.R[5] * t[2]);
        inv.t[2] = -(inv.R[6] * t[0] + inv.R[7] * t[1] + inv.R[8] * t[2]);
        return inv;
    }

    /**
     * @brief Composes two transformations: T_combined = T1 * T2.
     */
    [[nodiscard]] SE3 compose(const SE3& other) const noexcept {
        SE3 res;
        // R_new = R1 * R2
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                res.R[r * 3 + c] = R[r * 3 + 0] * other.R[0 * 3 + c] +
                                  R[r * 3 + 1] * other.R[1 * 3 + c] +
                                  R[r * 3 + 2] * other.R[2 * 3 + c];
            }
        }
        // t_new = R1 * t2 + t1
        res.t[0] = R[0] * other.t[0] + R[1] * other.t[1] + R[2] * other.t[2] + t[0];
        res.t[1] = R[3] * other.t[0] + R[4] * other.t[1] + R[5] * other.t[2] + t[1];
        res.t[2] = R[6] * other.t[0] + R[7] * other.t[1] + R[8] * other.t[2] + t[2];
        return res;
    }
};

} // namespace stv::geometry3d
