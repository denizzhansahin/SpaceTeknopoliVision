#pragma once

#include <cstdint>
#include <cstddef>
#include <array>
#include <cmath>
#include <algorithm>

namespace stv::geometry3d {

/**
 * @brief Pinhole camera intrinsic parameters and Brown-Conrady distortion model.
 */
struct PinholeIntrinsics {
    float fx{1.0f};
    float fy{1.0f};
    float cx{0.0f};
    float cy{0.0f};
    float k1{0.0f};
    float k2{0.0f};
    float p1{0.0f};
    float p2{0.0f};
    float k3{0.0f};
    float k4{0.0f}; // Kannala-Brandt 4th radial fisheye coefficient

    PinholeIntrinsics() = default;
    PinholeIntrinsics(float f_x, float f_y, float c_x, float c_y)
        : fx(f_x), fy(f_y), cx(c_x), cy(c_y) {}

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return std::isfinite(fx) && std::isfinite(fy) &&
               std::isfinite(cx) && std::isfinite(cy) &&
               fx > 1e-6f && fy > 1e-6f;
    }

    [[nodiscard]] constexpr bool has_distortion() const noexcept {
        return (std::abs(k1) > 1e-9f || std::abs(k2) > 1e-9f ||
                std::abs(p1) > 1e-9f || std::abs(p2) > 1e-9f ||
                std::abs(k3) > 1e-9f || std::abs(k4) > 1e-9f);
    }

    /**
     * @brief Returns scaled and cropped intrinsics (SPAT-T005).
     * For pixel p' = s * (p - crop_offset): fx' = fx * sx, cx' = (cx - crop_left) * sx.
     */
    [[nodiscard]] PinholeIntrinsics scale_and_crop(
        float scale_x,
        float scale_y,
        float crop_left = 0.0f,
        float crop_top = 0.0f
    ) const noexcept {
        PinholeIntrinsics out = *this;
        out.fx = fx * scale_x;
        out.fy = fy * scale_y;
        out.cx = (cx - crop_left) * scale_x;
        out.cy = (cy - crop_top) * scale_y;
        return out;
    }

    [[nodiscard]] std::array<float, 9> matrix_k() const noexcept {
        return {
            fx,   0.0f, cx,
            0.0f, fy,   cy,
            0.0f, 0.0f, 1.0f
        };
    }

    [[nodiscard]] std::array<float, 9> inverse_k() const noexcept {
        const float inv_fx = (std::abs(fx) > 1e-9f) ? (1.0f / fx) : 0.0f;
        const float inv_fy = (std::abs(fy) > 1e-9f) ? (1.0f / fy) : 0.0f;
        return {
            inv_fx, 0.0f,   -cx * inv_fx,
            0.0f,   inv_fy, -cy * inv_fy,
            0.0f,   0.0f,    1.0f
        };
    }

    /**
     * @brief Projects 3D camera frame point (X, Y, Z) to 2D image pixel (u, v).
     * @return True if point is in front of camera (Z > 0), False otherwise.
     */
    [[nodiscard]] bool project(const float X[3], float out_p[2], bool apply_distortion = false) const noexcept {
        if (!X || !out_p || !is_valid() ||
            !std::isfinite(X[0]) || !std::isfinite(X[1]) || !std::isfinite(X[2]) ||
            X[2] <= 1e-6f) {
            return false;
        }

        const float inv_z = 1.0f / X[2];
        float xn = X[0] * inv_z;
        float yn = X[1] * inv_z;

        if (apply_distortion) {
            const float r2 = xn * xn + yn * yn;
            const float r4 = r2 * r2;
            const float r6 = r4 * r2;
            const float radial = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;

            const float x_tangential = 2.0f * p1 * xn * yn + p2 * (r2 + 2.0f * xn * xn);
            const float y_tangential = p1 * (r2 + 2.0f * yn * yn) + 2.0f * p2 * xn * yn;

            xn = xn * radial + x_tangential;
            yn = yn * radial + y_tangential;
        }

        out_p[0] = fx * xn + cx;
        out_p[1] = fy * yn + cy;
        return true;
    }

    /**
     * @brief Projects 3D camera frame point using Kannala-Brandt equidistant fisheye model.
     * theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
     */
    [[nodiscard]] bool project_fisheye(const float X[3], float out_p[2]) const noexcept {
        if (!X || !out_p || !is_valid() ||
            !std::isfinite(X[0]) || !std::isfinite(X[1]) || !std::isfinite(X[2]) ||
            X[2] <= 1e-6f) {
            return false;
        }
        const double xn = static_cast<double>(X[0]) / static_cast<double>(X[2]);
        const double yn = static_cast<double>(X[1]) / static_cast<double>(X[2]);
        const double r = std::sqrt(xn * xn + yn * yn);
        double xd = xn;
        double yd = yn;
        if (r > 1e-8) {
            const double theta = std::atan(r);
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
            const double scale = theta_d / r;
            xd = xn * scale;
            yd = yn * scale;
        }
        out_p[0] = static_cast<float>(fx * xd + cx);
        out_p[1] = static_cast<float>(fy * yd + cy);
        return true;
    }

    /**
     * @brief Unprojects 2D pixel (u, v) with known depth Z to 3D point (X, Y, Z).
     */
    void unproject(float u, float v, float z, float out_X[3]) const noexcept {
        if (!out_X) return;
        const float inv_fx = (std::abs(fx) > 1e-9f) ? (1.0f / fx) : 0.0f;
        const float inv_fy = (std::abs(fy) > 1e-9f) ? (1.0f / fy) : 0.0f;

        out_X[0] = (u - cx) * inv_fx * z;
        out_X[1] = (v - cy) * inv_fy * z;
        out_X[2] = z;
    }

    /**
     * @brief Unprojects 2D pixel (u, v) to normalized camera coordinates (xn, yn)
     * with optional iterative Brown-Conrady distortion inversion.
     */
    [[nodiscard]] bool unproject_normalized(
        double u,
        double v,
        double& out_xn,
        double& out_yn,
        bool remove_distortion = false,
        int max_iters = 12
    ) const noexcept {
        if (!is_valid() || !std::isfinite(u) || !std::isfinite(v)) {
            return false;
        }
        const double xd = (u - static_cast<double>(cx)) / static_cast<double>(fx);
        const double yd = (v - static_cast<double>(cy)) / static_cast<double>(fy);
        double xn = xd;
        double yn = yd;

        if (remove_distortion && has_distortion()) {
            for (int i = 0; i < max_iters; ++i) {
                const double r2 = xn * xn + yn * yn;
                const double r4 = r2 * r2;
                const double r6 = r4 * r2;
                const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
                if (std::abs(radial) < 1e-9) {
                    break;
                }
                const double dx_tan = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
                const double dy_tan = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
                xn = (xd - dx_tan) / radial;
                yn = (yd - dy_tan) / radial;
            }
        }
        out_xn = xn;
        out_yn = yn;
        return std::isfinite(out_xn) && std::isfinite(out_yn);
    }

    /**
     * @brief Unprojects fisheye pixel (u, v) to normalized (xn, yn) via Newton-Raphson inversion.
     */
    [[nodiscard]] bool unproject_fisheye_normalized(
        double u,
        double v,
        double& out_xn,
        double& out_yn,
        int max_iters = 15
    ) const noexcept {
        if (!is_valid() || !std::isfinite(u) || !std::isfinite(v)) {
            return false;
        }
        const double xd = (u - static_cast<double>(cx)) / static_cast<double>(fx);
        const double yd = (v - static_cast<double>(cy)) / static_cast<double>(fy);
        const double theta_d = std::sqrt(xd * xd + yd * yd);
        if (theta_d < 1e-10) {
            out_xn = 0.0;
            out_yn = 0.0;
            return true;
        }
        double theta = theta_d;
        for (int i = 0; i < max_iters; ++i) {
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double f = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d;
            const double df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8;
            if (std::abs(df) < 1e-9) {
                break;
            }
            const double step = f / df;
            theta -= step;
            if (std::abs(step) < 1e-12) {
                break;
            }
        }
        if (theta <= -1.57079632679 || theta >= 1.57079632679) {
            return false; // Beyond 180 deg FOV pinhole tangent plane
        }
        const double r = std::tan(theta);
        const double scale = r / theta_d;
        out_xn = xd * scale;
        out_yn = yd * scale;
        return std::isfinite(out_xn) && std::isfinite(out_yn);
    }

    /**
     * @brief Computes normalized ray direction vector from camera optical center through pixel (u, v).
     */
    void ray_direction(float u, float v, float out_ray[3]) const noexcept {
        if (!out_ray) return;
        const float inv_fx = (std::abs(fx) > 1e-9f) ? (1.0f / fx) : 0.0f;
        const float inv_fy = (std::abs(fy) > 1e-9f) ? (1.0f / fy) : 0.0f;

        const float rx = (u - cx) * inv_fx;
        const float ry = (v - cy) * inv_fy;
        const float rz = 1.0f;
        const float norm = std::sqrt(rx * rx + ry * ry + rz * rz);
        const float inv_norm = (norm > 1e-9f) ? (1.0f / norm) : 1.0f;

        out_ray[0] = rx * inv_norm;
        out_ray[1] = ry * inv_norm;
        out_ray[2] = rz * inv_norm;
    }
};

} // namespace stv::geometry3d
