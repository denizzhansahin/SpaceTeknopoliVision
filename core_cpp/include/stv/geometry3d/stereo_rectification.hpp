#pragma once

#include "stv/geometry3d/camera_intrinsics.hpp"
#include <array>
#include <cmath>

namespace stv::geometry3d {

/**
 * @brief Computes Essential Matrix E = [t]_x * R between two camera views.
 */
inline std::array<float, 9> compute_essential_matrix(const float R[9], const float t[3]) noexcept {
    // [t]_x skew-symmetric matrix:
    // [  0   -t2   t1 ]
    // [  t2   0   -t0 ]
    // [ -t1   t0    0 ]
    const float tx = t[0], ty = t[1], tz = t[2];
    const float tx_mat[9] = {
         0.0f, -tz,   ty,
         tz,    0.0f, -tx,
        -ty,    tx,    0.0f
    };

    std::array<float, 9> E{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            E[r * 3 + c] = tx_mat[r * 3 + 0] * R[0 * 3 + c] +
                           tx_mat[r * 3 + 1] * R[1 * 3 + c] +
                           tx_mat[r * 3 + 2] * R[2 * 3 + c];
        }
    }
    return E;
}

/**
 * @brief Computes Fundamental Matrix F = K2^-T * E * K1^-1.
 */
inline std::array<float, 9> compute_fundamental_matrix(
    const PinholeIntrinsics& K1,
    const PinholeIntrinsics& K2,
    const float E[9]
) noexcept {
    const auto inv_k1 = K1.inverse_k();
    const auto inv_k2 = K2.inverse_k();

    // inv_k2_T = transpose of inv_k2
    float inv_k2_T[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            inv_k2_T[r * 3 + c] = inv_k2[c * 3 + r];
        }
    }

    // M = inv_k2_T * E
    float M[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            M[r * 3 + c] = inv_k2_T[r * 3 + 0] * E[0 * 3 + c] +
                           inv_k2_T[r * 3 + 1] * E[1 * 3 + c] +
                           inv_k2_T[r * 3 + 2] * E[2 * 3 + c];
        }
    }

    // F = M * inv_k1
    std::array<float, 9> F{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F[r * 3 + c] = M[r * 3 + 0] * inv_k1[0 * 3 + c] +
                           M[r * 3 + 1] * inv_k1[1 * 3 + c] +
                           M[r * 3 + 2] * inv_k1[2 * 3 + c];
        }
    }
    return F;
}

/**
 * @brief Converts horizontal stereo disparity d = u1 - u2 into physical depth Z = (f * b) / d.
 * @param disparity Disparity in pixels. Must be > 1e-4.
 * @param focal_length Camera focal length in pixels.
 * @param baseline Physical baseline distance between left and right optical centers in meters.
 * @return Physical metric depth Z. Returns 0.0f if disparity is non-positive or degenerate.
 */
inline float disparity_to_depth(float disparity, float focal_length, float baseline) noexcept {
    if (disparity <= 1e-4f || focal_length <= 0.0f || baseline <= 0.0f) {
        return 0.0f;
    }
    return (focal_length * baseline) / disparity;
}

/**
 * @brief Evaluates algebraic epipolar error p2^T * F * p1.
 */
inline float epipolar_error(const float p1[2], const float p2[2], const float F[9]) noexcept {
    if (!p1 || !p2 || !F) return 0.0f;
    const float p1_h[3] = {p1[0], p1[1], 1.0f};
    const float p2_h[3] = {p2[0], p2[1], 1.0f};

    // Fp1 = F * p1_h
    float Fp1[3];
    for (int r = 0; r < 3; ++r) {
        Fp1[r] = F[r * 3 + 0] * p1_h[0] + F[r * 3 + 1] * p1_h[1] + F[r * 3 + 2] * p1_h[2];
    }

    // p2_h^T * Fp1
    return p2_h[0] * Fp1[0] + p2_h[1] * Fp1[1] + p2_h[2] * Fp1[2];
}

} // namespace stv::geometry3d
