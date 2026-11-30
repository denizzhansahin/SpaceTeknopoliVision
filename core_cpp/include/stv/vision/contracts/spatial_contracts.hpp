#pragma once

#include <cstdint>
#include <cmath>
#include <array>
#include <string_view>
#include <algorithm>
#include "stv/vision/contracts/status.hpp"
#include "stv/vision/contracts/coordinate_frame.hpp"
#include "stv/vision/contracts/image_spec.hpp"
#include "stv/geometry3d/se3.hpp"
#include "stv/geometry3d/camera_intrinsics.hpp"

namespace stv::vision {

/**
 * Schema version constant for Planlama-19 Phase 1 spatial contracts.
 */
inline constexpr uint32_t kSpatialContractSchemaVersion = 1;

// ============================================================================
// 1. Time Semantics & Clock Domains (Planlama-19 Section 4.5)
// ============================================================================

enum class ClockDomain : uint8_t {
    Monotonic = 0,
    SensorHardware,
    WallClockUtc,
    ReplaySynthetic
};

struct Timestamp {
    int64_t capture_timestamp_ns{0};
    int64_t monotonic_timestamp_ns{0};
    int64_t wall_clock_timestamp_ns{0};
    int64_t clock_offset_sigma_ns{0};
    ClockDomain domain{ClockDomain::Monotonic};

    [[nodiscard]] constexpr Status validate() const noexcept {
        if (capture_timestamp_ns < 0 || monotonic_timestamp_ns < 0 || wall_clock_timestamp_ns < 0) {
            return Status::InvalidArgument("Timestamp values cannot be negative");
        }
        if (clock_offset_sigma_ns < 0) {
            return Status::InvalidArgument("Clock offset sigma cannot be negative");
        }
        return Status::Ok();
    }

    [[nodiscard]] constexpr double dt_seconds(const Timestamp& previous) const noexcept {
        const int64_t cur = (monotonic_timestamp_ns > 0 && previous.monotonic_timestamp_ns > 0)
                                ? monotonic_timestamp_ns
                                : capture_timestamp_ns;
        const int64_t prev = (monotonic_timestamp_ns > 0 && previous.monotonic_timestamp_ns > 0)
                                 ? previous.monotonic_timestamp_ns
                                 : previous.capture_timestamp_ns;
        return static_cast<double>(cur - prev) * 1e-9;
    }
};

// ============================================================================
// 2. Strongly-Typed Identity Hierarchy (Planlama-19 Section 12.1 & 24)
// ============================================================================

struct SessionId {
    uint64_t value{0};
    constexpr bool operator==(const SessionId& o) const noexcept { return value == o.value; }
    constexpr bool operator!=(const SessionId& o) const noexcept { return value != o.value; }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0; }
};

struct StreamId {
    uint64_t value{0};
    constexpr bool operator==(const StreamId& o) const noexcept { return value == o.value; }
    constexpr bool operator!=(const StreamId& o) const noexcept { return value != o.value; }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0; }
};

struct FrameKey {
    SessionId session_id{1};
    StreamId stream_id{1};
    uint64_t sequence_id{0};
    int64_t capture_timestamp_ns{0};

    constexpr bool operator==(const FrameKey& o) const noexcept {
        return session_id == o.session_id &&
               stream_id == o.stream_id &&
               sequence_id == o.sequence_id &&
               capture_timestamp_ns == o.capture_timestamp_ns;
    }
    constexpr bool operator!=(const FrameKey& o) const noexcept { return !(*this == o); }
};

/**
 * Ephemeral stream-scoped track ID.
 * Track IDs from different streams NEVER compare equal even if local_track_id matches.
 */
struct TrackId {
    StreamId stream_id{0};
    uint64_t local_track_id{0};

    constexpr bool operator==(const TrackId& o) const noexcept {
        return stream_id == o.stream_id && local_track_id == o.local_track_id;
    }
    constexpr bool operator!=(const TrackId& o) const noexcept { return !(*this == o); }
    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return stream_id.is_valid() && local_track_id != 0;
    }
};

/**
 * Persistent cross-session physical object instance identity hypothesis.
 */
struct EntityId {
    uint64_t value{0};
    constexpr bool operator==(const EntityId& o) const noexcept { return value == o.value; }
    constexpr bool operator!=(const EntityId& o) const noexcept { return value != o.value; }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0; }
};

struct MapId {
    uint64_t value{0};
    constexpr bool operator==(const MapId& o) const noexcept { return value == o.value; }
    constexpr bool operator!=(const MapId& o) const noexcept { return value != o.value; }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0; }
};

struct MapRevisionId {
    MapId map_id{1};
    uint64_t revision{0};
    constexpr bool operator==(const MapRevisionId& o) const noexcept {
        return map_id == o.map_id && revision == o.revision;
    }
    constexpr bool operator!=(const MapRevisionId& o) const noexcept { return !(*this == o); }
};

struct ObservationId {
    uint64_t value{0};
    constexpr bool operator==(const ObservationId& o) const noexcept { return value == o.value; }
    constexpr bool operator!=(const ObservationId& o) const noexcept { return value != o.value; }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0; }
};

struct CalibrationId {
    uint64_t value{0};
    uint32_t revision{1};
    constexpr bool operator==(const CalibrationId& o) const noexcept {
        return value == o.value && revision == o.revision;
    }
    constexpr bool operator!=(const CalibrationId& o) const noexcept { return !(*this == o); }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0; }
};

struct ModelManifestId {
    uint64_t value{0};
    uint32_t version{1};
    constexpr bool operator==(const ModelManifestId& o) const noexcept {
        return value == o.value && version == o.version;
    }
    constexpr bool operator!=(const ModelManifestId& o) const noexcept { return !(*this == o); }
    [[nodiscard]] constexpr bool is_valid() const noexcept { return value != 0 && version > 0; }
};

/**
 * Identifies a specific 3D/2D coordinate frame instance (e.g. ObjectFrame for entity_id=i,
 * MapFrame for submap_id=m, or CameraOpticalFrame for camera_id=c).
 */
struct CoordinateFrameId {
    CoordinateFrameType type{CoordinateFrameType::WorldFrame};
    uint64_t instance_id{0};

    constexpr CoordinateFrameId() noexcept = default;
    constexpr CoordinateFrameId(CoordinateFrameType t, uint64_t id = 0) noexcept
        : type(t), instance_id(id) {}

    static constexpr CoordinateFrameId World(uint64_t id = 0) noexcept {
        return CoordinateFrameId{CoordinateFrameType::WorldFrame, id};
    }
    static constexpr CoordinateFrameId Map(uint64_t submap_id = 0) noexcept {
        return CoordinateFrameId{CoordinateFrameType::MapFrame, submap_id};
    }
    static constexpr CoordinateFrameId Body(uint64_t rig_id = 0) noexcept {
        return CoordinateFrameId{CoordinateFrameType::BodyFrame, rig_id};
    }
    static constexpr CoordinateFrameId Camera(uint64_t camera_id = 0) noexcept {
        return CoordinateFrameId{CoordinateFrameType::CameraOpticalFrame, camera_id};
    }
    static constexpr CoordinateFrameId Object(EntityId entity_id) noexcept {
        return CoordinateFrameId{CoordinateFrameType::ObjectFrame, entity_id.value};
    }
    static constexpr CoordinateFrameId Imu(uint64_t imu_id = 0) noexcept {
        return CoordinateFrameId{CoordinateFrameType::ImuFrame, imu_id};
    }
    static constexpr CoordinateFrameId Navigation(uint64_t nav_id = 0) noexcept {
        return CoordinateFrameId{CoordinateFrameType::NavigationFrame, nav_id};
    }

    constexpr bool operator==(const CoordinateFrameId& o) const noexcept {
        return type == o.type && instance_id == o.instance_id;
    }
    constexpr bool operator!=(const CoordinateFrameId& o) const noexcept {
        return !(*this == o);
    }
};

// ============================================================================
// 3. 3D Point & Positive Semi-Definite Covariance (Planlama-19 Section 42.3)
// ============================================================================

template <typename T = double>
struct Point3D {
    T x{0};
    T y{0};
    T z{0};

    constexpr Point3D() noexcept = default;
    constexpr Point3D(T px, T py, T pz) noexcept : x(px), y(py), z(pz) {}

    [[nodiscard]] double norm() const noexcept {
        return std::sqrt(static_cast<double>(x) * x +
                         static_cast<double>(y) * y +
                         static_cast<double>(z) * z);
    }

    [[nodiscard]] double distance_to(const Point3D& o) const noexcept {
        const double dx = static_cast<double>(x) - o.x;
        const double dy = static_cast<double>(y) - o.y;
        const double dz = static_cast<double>(z) - o.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }
};

struct Covariance3D {
    std::array<double, 9> data{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };

    static constexpr Covariance3D isotropic(double variance) noexcept {
        Covariance3D c;
        c.data = {
            variance, 0.0, 0.0,
            0.0, variance, 0.0,
            0.0, 0.0, variance
        };
        return c;
    }

    void symmetrize() noexcept {
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = r + 1; c < 3; ++c) {
                const double avg = 0.5 * (data[r * 3 + c] + data[c * 3 + r]);
                data[r * 3 + c] = avg;
                data[c * 3 + r] = avg;
            }
        }
    }

    [[nodiscard]] Status validate_psd(double tol = 1e-7) const noexcept {
        for (double v : data) {
            if (!std::isfinite(v)) {
                return Status::NumericFailure("Covariance3D contains NaN or Inf");
            }
        }
        // Symmetry check
        for (size_t r = 0; r < 3; ++r) {
            if (data[r * 3 + r] < -tol) {
                return Status::NumericFailure("Covariance3D has negative diagonal variance");
            }
            for (size_t c = r + 1; c < 3; ++c) {
                if (std::abs(data[r * 3 + c] - data[c * 3 + r]) > tol) {
                    return Status::NumericFailure("Covariance3D is not symmetric");
                }
            }
        }
        // Sylvester's criterion with small regularization eps for semi-definite check
        const double eps = std::max(tol, 1e-9);
        const double a00 = data[0] + eps;
        const double a01 = data[1];
        const double a02 = data[2];
        const double a11 = data[4] + eps;
        const double a12 = data[5];
        const double a22 = data[8] + eps;

        if (a00 <= 0.0) {
            return Status::NumericFailure("Covariance3D leading principal minor 1 failed");
        }
        const double minor2 = a00 * a11 - a01 * a01;
        if (minor2 <= 0.0) {
            return Status::NumericFailure("Covariance3D leading principal minor 2 failed");
        }
        const double det3 = a00 * (a11 * a22 - a12 * a12) -
                            a01 * (a01 * a22 - a12 * a02) +
                            a02 * (a01 * a12 - a11 * a02);
        if (det3 <= 0.0) {
            return Status::NumericFailure("Covariance3D determinant is negative (not PSD)");
        }
        return Status::Ok();
    }
};

struct Covariance6D {
    std::array<double, 36> data{};

    constexpr Covariance6D() noexcept {
        for (size_t i = 0; i < 6; ++i) {
            data[i * 6 + i] = 1.0;
        }
    }

    static constexpr Covariance6D diagonal(
        double var_tx, double var_ty, double var_tz,
        double var_rx, double var_ry, double var_rz
    ) noexcept {
        Covariance6D c;
        c.data.fill(0.0);
        c.data[0 * 6 + 0] = var_tx;
        c.data[1 * 6 + 1] = var_ty;
        c.data[2 * 6 + 2] = var_tz;
        c.data[3 * 6 + 3] = var_rx;
        c.data[4 * 6 + 4] = var_ry;
        c.data[5 * 6 + 5] = var_rz;
        return c;
    }

    void symmetrize() noexcept {
        for (size_t r = 0; r < 6; ++r) {
            for (size_t c = r + 1; c < 6; ++c) {
                const double avg = 0.5 * (data[r * 6 + c] + data[c * 6 + r]);
                data[r * 6 + c] = avg;
                data[c * 6 + r] = avg;
            }
        }
    }

    [[nodiscard]] Status validate_psd(double tol = 1e-7) const noexcept {
        for (double v : data) {
            if (!std::isfinite(v)) {
                return Status::NumericFailure("Covariance6D contains NaN or Inf");
            }
        }
        for (size_t r = 0; r < 6; ++r) {
            if (data[r * 6 + r] < -tol) {
                return Status::NumericFailure("Covariance6D has negative diagonal variance");
            }
            for (size_t c = r + 1; c < 6; ++c) {
                if (std::abs(data[r * 6 + c] - data[c * 6 + r]) > tol) {
                    return Status::NumericFailure("Covariance6D is not symmetric");
                }
            }
        }
        // Regularized Cholesky L*L^T check for positive semi-definiteness
        const double reg = std::max(tol, 1e-9);
        std::array<double, 36> L{};
        for (size_t i = 0; i < 6; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = data[i * 6 + j];
                if (i == j) sum += reg;
                for (size_t k = 0; k < j; ++k) {
                    sum -= L[i * 6 + k] * L[j * 6 + k];
                }
                if (i == j) {
                    if (sum <= 0.0) {
                        return Status::NumericFailure("Covariance6D failed Cholesky PSD check");
                    }
                    L[i * 6 + j] = std::sqrt(sum);
                } else {
                    L[i * 6 + j] = sum / L[j * 6 + j];
                }
            }
        }
        return Status::Ok();
    }

    [[nodiscard]] Covariance3D position_block() const noexcept {
        Covariance3D out;
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                out.data[r * 3 + c] = data[r * 6 + c];
            }
        }
        return out;
    }

    [[nodiscard]] Covariance3D rotation_block() const noexcept {
        Covariance3D out;
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                out.data[r * 3 + c] = data[(r + 3) * 6 + (c + 3)];
            }
        }
        return out;
    }
};

// ============================================================================
// 4. Frame-Checked Transform3D over SE(3) (Planlama-19 Section 4.2 & ADR-0002)
// ============================================================================

/**
 * Rigid-body 3D transformation T_{to <- from} in SE(3).
 *
 * Maps a point expressed in `from_frame` (B) into `to_frame` (A):
 *   p_to = R * p_from + t
 *
 * Composition `T_A_B.compose(T_B_C, out)` enforces `T_A_B.from_frame == T_B_C.to_frame`.
 */
struct Transform3D {
    CoordinateFrameId from_frame{CoordinateFrameId::Camera()};
    CoordinateFrameId to_frame{CoordinateFrameId::World()};
    int64_t timestamp_ns{0};
    MapRevisionId map_revision{};
    std::array<double, 9> R{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    std::array<double, 3> t{0.0, 0.0, 0.0};

    static constexpr Transform3D identity(
        CoordinateFrameId from = CoordinateFrameId::World(),
        CoordinateFrameId to = CoordinateFrameId::World(),
        int64_t ts_ns = 0
    ) noexcept {
        Transform3D tf;
        tf.from_frame = from;
        tf.to_frame = to;
        tf.timestamp_ns = ts_ns;
        return tf;
    }

    static Transform3D from_se3(
        const stv::geometry3d::SE3& se3,
        CoordinateFrameId from,
        CoordinateFrameId to,
        int64_t ts_ns = 0,
        MapRevisionId rev = {}
    ) noexcept {
        Transform3D tf;
        tf.from_frame = from;
        tf.to_frame = to;
        tf.timestamp_ns = ts_ns;
        tf.map_revision = rev;
        for (size_t i = 0; i < 9; ++i) tf.R[i] = static_cast<double>(se3.R[i]);
        for (size_t i = 0; i < 3; ++i) tf.t[i] = static_cast<double>(se3.t[i]);
        return tf;
    }

    [[nodiscard]] stv::geometry3d::SE3 to_se3() const noexcept {
        stv::geometry3d::SE3 se3;
        for (size_t i = 0; i < 9; ++i) se3.R[i] = static_cast<float>(R[i]);
        for (size_t i = 0; i < 3; ++i) se3.t[i] = static_cast<float>(t[i]);
        return se3;
    }

    /**
     * Constructs Transform3D from unit quaternion [qw, qx, qy, qz] and translation [tx, ty, tz].
     * Rejects near-zero quaternion norm per Planlama-19 Section 42.2.
     */
    [[nodiscard]] static Status from_quaternion(
        double qw, double qx, double qy, double qz,
        double tx, double ty, double tz,
        CoordinateFrameId from,
        CoordinateFrameId to,
        Transform3D& out,
        int64_t ts_ns = 0
    ) noexcept {
        if (!std::isfinite(qw) || !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz) ||
            !std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) {
            return Status::NumericFailure("Quaternion or translation contains NaN/Inf");
        }
        const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (norm < 1e-9) {
            return Status::NumericFailure("Quaternion norm is near zero; cannot normalize");
        }
        const double inv = 1.0 / norm;
        qw *= inv; qx *= inv; qy *= inv; qz *= inv;

        out.from_frame = from;
        out.to_frame = to;
        out.timestamp_ns = ts_ns;
        out.R[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
        out.R[1] = 2.0 * (qx * qy - qz * qw);
        out.R[2] = 2.0 * (qx * qz + qy * qw);

        out.R[3] = 2.0 * (qx * qy + qz * qw);
        out.R[4] = 1.0 - 2.0 * (qx * qx + qz * qz);
        out.R[5] = 2.0 * (qy * qz - qx * qw);

        out.R[6] = 2.0 * (qx * qz - qy * qw);
        out.R[7] = 2.0 * (qy * qz + qx * qw);
        out.R[8] = 1.0 - 2.0 * (qx * qx + qy * qy);

        out.t = {tx, ty, tz};
        return Status::Ok();
    }

    /**
     * Constructs Transform3D from Rodrigues rotation vector [rx, ry, rz] and translation [tx, ty, tz].
     * Uses Taylor expansion for small angles per Planlama-19 Section 4.3.
     */
    [[nodiscard]] static Status from_rotation_vector(
        double rx, double ry, double rz,
        double tx, double ty, double tz,
        CoordinateFrameId from,
        CoordinateFrameId to,
        Transform3D& out,
        int64_t ts_ns = 0
    ) noexcept {
        if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz) ||
            !std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) {
            return Status::NumericFailure("Rotation vector or translation contains NaN/Inf");
        }
        const double theta2 = rx * rx + ry * ry + rz * rz;
        const double theta = std::sqrt(theta2);

        double a = 1.0;
        double b = 0.5;
        if (theta > 1e-8) {
            a = std::sin(theta) / theta;
            b = (1.0 - std::cos(theta)) / theta2;
        } else {
            a = 1.0 - theta2 / 6.0;
            b = 0.5 - theta2 / 24.0;
        }

        // Skew-symmetric matrix [phi]_x and [phi]_x^2
        const double kx2 = rx * rx, ky2 = ry * ry, kz2 = rz * rz;
        out.from_frame = from;
        out.to_frame = to;
        out.timestamp_ns = ts_ns;

        out.R[0] = 1.0 - b * (ky2 + kz2);
        out.R[1] = -a * rz + b * rx * ry;
        out.R[2] = a * ry + b * rx * rz;

        out.R[3] = a * rz + b * rx * ry;
        out.R[4] = 1.0 - b * (kx2 + kz2);
        out.R[5] = -a * rx + b * ry * rz;

        out.R[6] = -a * ry + b * rx * rz;
        out.R[7] = a * rx + b * ry * rz;
        out.R[8] = 1.0 - b * (kx2 + ky2);

        out.t = {tx, ty, tz};
        return Status::Ok();
    }

    [[nodiscard]] std::array<double, 4> to_quaternion() const noexcept {
        const double trace = R[0] + R[4] + R[8];
        double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
        if (trace > 0.0) {
            const double s = 0.5 / std::sqrt(trace + 1.0);
            qw = 0.25 / s;
            qx = (R[7] - R[5]) * s;
            qy = (R[2] - R[6]) * s;
            qz = (R[3] - R[1]) * s;
        } else if (R[0] > R[4] && R[0] > R[8]) {
            const double s = 2.0 * std::sqrt(1.0 + R[0] - R[4] - R[8]);
            qw = (R[7] - R[5]) / s;
            qx = 0.25 * s;
            qy = (R[1] + R[3]) / s;
            qz = (R[2] + R[6]) / s;
        } else if (R[4] > R[8]) {
            const double s = 2.0 * std::sqrt(1.0 + R[4] - R[0] - R[8]);
            qw = (R[2] - R[6]) / s;
            qx = (R[1] + R[3]) / s;
            qy = 0.25 * s;
            qz = (R[5] + R[7]) / s;
        } else {
            const double s = 2.0 * std::sqrt(1.0 + R[8] - R[0] - R[4]);
            qw = (R[3] - R[1]) / s;
            qx = (R[2] + R[6]) / s;
            qy = (R[5] + R[7]) / s;
            qz = 0.25 * s;
        }
        const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (n > 1e-12) {
            return {qw / n, qx / n, qy / n, qz / n};
        }
        return {1.0, 0.0, 0.0, 0.0};
    }

    /**
     * Geodesic rotation angle between two transforms in radians: theta = 2 * arccos(|q1^T q2|).
     */
    [[nodiscard]] double geodesic_angle_rad(const Transform3D& other) const noexcept {
        const auto q1 = to_quaternion();
        const auto q2 = other.to_quaternion();
        double dot = std::abs(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]);
        dot = std::clamp(dot, 0.0, 1.0);
        return 2.0 * std::acos(dot);
    }

    [[nodiscard]] Status validate_orthonormal(double tol = 1e-5) const noexcept {
        for (double v : R) {
            if (!std::isfinite(v)) return Status::NumericFailure("Rotation matrix contains NaN/Inf");
        }
        for (double v : t) {
            if (!std::isfinite(v)) return Status::NumericFailure("Translation vector contains NaN/Inf");
        }
        // Check R^T * R = I
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                double dot = 0.0;
                for (size_t k = 0; k < 3; ++k) {
                    dot += R[k * 3 + r] * R[k * 3 + c];
                }
                const double expected = (r == c) ? 1.0 : 0.0;
                if (std::abs(dot - expected) > tol) {
                    return Status::NumericFailure("Rotation matrix is not orthogonal (R^T R != I)");
                }
            }
        }
        // Check det(R) == +1
        const double det = R[0] * (R[4] * R[8] - R[5] * R[7]) -
                           R[1] * (R[3] * R[8] - R[5] * R[6]) +
                           R[2] * (R[3] * R[7] - R[4] * R[6]);
        if (std::abs(det - 1.0) > tol) {
            return Status::NumericFailure("Rotation matrix determinant is not +1 (not in SO(3))");
        }
        return Status::Ok();
    }

    [[nodiscard]] Point3D<double> apply(const Point3D<double>& p) const noexcept {
        return Point3D<double>{
            R[0] * p.x + R[1] * p.y + R[2] * p.z + t[0],
            R[3] * p.x + R[4] * p.y + R[5] * p.z + t[1],
            R[6] * p.x + R[7] * p.y + R[8] * p.z + t[2]
        };
    }

    [[nodiscard]] Covariance3D propagate_covariance(const Covariance3D& cov_from) const noexcept {
        // Sigma_to = R * Sigma_from * R^T
        std::array<double, 9> temp{};
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                temp[r * 3 + c] = R[r * 3 + 0] * cov_from.data[0 * 3 + c] +
                                  R[r * 3 + 1] * cov_from.data[1 * 3 + c] +
                                  R[r * 3 + 2] * cov_from.data[2 * 3 + c];
            }
        }
        Covariance3D out;
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                out.data[r * 3 + c] = temp[r * 3 + 0] * R[c * 3 + 0] +
                                      temp[r * 3 + 1] * R[c * 3 + 1] +
                                      temp[r * 3 + 2] * R[c * 3 + 2];
            }
        }
        out.symmetrize();
        return out;
    }

    [[nodiscard]] Transform3D inverse() const noexcept {
        Transform3D inv;
        inv.from_frame = to_frame;
        inv.to_frame = from_frame;
        inv.timestamp_ns = timestamp_ns;
        inv.map_revision = map_revision;

        inv.R[0] = R[0]; inv.R[1] = R[3]; inv.R[2] = R[6];
        inv.R[3] = R[1]; inv.R[4] = R[4]; inv.R[5] = R[7];
        inv.R[6] = R[2]; inv.R[7] = R[5]; inv.R[8] = R[8];

        inv.t[0] = -(inv.R[0] * t[0] + inv.R[1] * t[1] + inv.R[2] * t[2]);
        inv.t[1] = -(inv.R[3] * t[0] + inv.R[4] * t[1] + inv.R[5] * t[2]);
        inv.t[2] = -(inv.R[6] * t[0] + inv.R[7] * t[1] + inv.R[8] * t[2]);
        return inv;
    }

    /**
     * Composes T_{A <- B} * T_{B <- C} = T_{A <- C}.
     * Fails with StatusCode::FrameMismatch if `this->from_frame != other.to_frame`.
     */
    [[nodiscard]] Status compose(const Transform3D& other, Transform3D& out) const noexcept {
        if (this->from_frame != other.to_frame) {
            return Status::FrameMismatch(
                "Transform3D::compose frame mismatch: T_AB.from_frame must equal T_BC.to_frame"
            );
        }
        Transform3D res;
        res.from_frame = other.from_frame;
        res.to_frame = this->to_frame;
        res.timestamp_ns = std::max(this->timestamp_ns, other.timestamp_ns);
        res.map_revision = (this->map_revision.revision >= other.map_revision.revision)
                               ? this->map_revision
                               : other.map_revision;

        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                res.R[r * 3 + c] = R[r * 3 + 0] * other.R[0 * 3 + c] +
                                   R[r * 3 + 1] * other.R[1 * 3 + c] +
                                   R[r * 3 + 2] * other.R[2 * 3 + c];
            }
        }
        res.t[0] = R[0] * other.t[0] + R[1] * other.t[1] + R[2] * other.t[2] + t[0];
        res.t[1] = R[3] * other.t[0] + R[4] * other.t[1] + R[5] * other.t[2] + t[1];
        res.t[2] = R[6] * other.t[0] + R[7] * other.t[1] + R[8] * other.t[2] + t[2];
        out = res;
        return Status::Ok();
    }
};

// ============================================================================
// 5. Camera Model Contract (Planlama-19 Section 4.4 & 5)
// ============================================================================

enum class CameraModelType : uint8_t {
    Pinhole = 0,
    BrownConrady,
    FisheyeKannalaBrandt
};

struct CameraModelSpec {
    CalibrationId calibration_id{1, 1};
    CoordinateFrameId camera_frame{CoordinateFrameId::Camera(0)};
    CameraModelType model_type{CameraModelType::BrownConrady};
    uint32_t width{0};
    uint32_t height{0};
    stv::geometry3d::PinholeIntrinsics intrinsics{};

    [[nodiscard]] Status validate() const noexcept {
        if (!calibration_id.is_valid()) {
            return Status::CalibrationInvalid("CameraModelSpec calibration_id must be non-zero");
        }
        if (width == 0 || height == 0) {
            return Status::CalibrationInvalid("CameraModelSpec resolution must be positive");
        }
        if (intrinsics.fx <= 0.0f || intrinsics.fy <= 0.0f ||
            !std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy)) {
            return Status::CalibrationInvalid("CameraModelSpec focal lengths fx, fy must be positive and finite");
        }
        return Status::Ok();
    }

    /**
     * Enforces Planlama-19 Section 4.4 rule: resolution change without explicit scaling/crop
     * invalidates intrinsics.
     */
    [[nodiscard]] Status validate_for_image_spec(const ImageSpec& img_spec) const noexcept {
        auto st = validate();
        if (!st.ok()) return st;
        if (img_spec.width != width || img_spec.height != height) {
            return Status::CalibrationInvalid(
                "ImageSpec resolution does not match calibrated CameraModelSpec dimensions"
            );
        }
        return Status::Ok();
    }
};

// ============================================================================
// 6. PoseEstimate, FramePacketHeader, Entity & WorldState Contracts (Section 26)
// ============================================================================

enum class TrackingStatus : uint8_t {
    Initializing = 0,
    Tracking,
    Degraded,
    Lost,
    Relocalizing,
    Relocalized,
    Failed
};

enum class ScaleStatus : uint8_t {
    MetricConfirmed = 0,
    RelativeUnscaled,
    AnchoredPrior,
    Unknown
};

struct PoseEstimate {
    FrameKey frame_key{};
    Transform3D T_world_from_camera{};
    Covariance6D covariance{};
    TrackingStatus tracking_status{TrackingStatus::Initializing};
    ScaleStatus scale_status{ScaleStatus::Unknown};
    MapRevisionId map_revision{};
    uint32_t inlier_count{0};
    float inlier_ratio{0.0f};
    float reprojection_rmse_px{0.0f};

    [[nodiscard]] constexpr bool is_fresh(int64_t query_timestamp_ns, int64_t max_age_ns) const noexcept {
        if (query_timestamp_ns < frame_key.capture_timestamp_ns) {
            return false;
        }
        return (query_timestamp_ns - frame_key.capture_timestamp_ns) <= max_age_ns;
    }

    [[nodiscard]] bool is_usable_for_mapping() const noexcept {
        if (tracking_status != TrackingStatus::Tracking &&
            tracking_status != TrackingStatus::Relocalized) {
            return false;
        }
        if (scale_status != ScaleStatus::MetricConfirmed &&
            scale_status != ScaleStatus::AnchoredPrior) {
            return false;
        }
        return covariance.validate_psd().ok() && T_world_from_camera.validate_orthonormal().ok();
    }
};

struct FramePacketHeader {
    FrameKey frame_key{};
    Timestamp timestamp{};
    ImageSpec image_spec{};
    CalibrationId calibration_id{};
    uint32_t drop_count{0};
    float frame_quality_score{1.0f};
    bool has_depth{false};
    bool has_imu{false};

    [[nodiscard]] Status validate() const noexcept {
        auto ts_st = timestamp.validate();
        if (!ts_st.ok()) return ts_st;
        auto img_st = image_spec.validate();
        if (!img_st.ok()) return img_st;
        if (!std::isfinite(frame_quality_score) || frame_quality_score < 0.0f || frame_quality_score > 1.0f) {
            return Status::InvalidArgument("FramePacketHeader quality score must be in [0, 1]");
        }
        return Status::Ok();
    }
};

enum class IdentityStatus : uint8_t {
    Provisional = 0,
    Confirmed,
    Ambiguous,
    Archived
};

enum class IdentityDecisionState : uint8_t {
    Matched = 0,
    AmbiguousHold,
    NewProvisional,
    RejectedGate
};

struct IdentityHypothesis {
    EntityId candidate_entity_id{};
    float posterior_probability{0.0f};
    float runner_up_margin{0.0f};
    float appearance_score{0.0f};
    float geometry_score{0.0f};
    float motion_score{0.0f};
    float mahalanobis_distance_sq{0.0f};
    IdentityDecisionState decision_state{IdentityDecisionState::AmbiguousHold};

    [[nodiscard]] Status validate() const noexcept {
        if (!std::isfinite(posterior_probability) || posterior_probability < 0.0f || posterior_probability > 1.0f) {
            return Status::InvalidArgument("IdentityHypothesis posterior_probability must be in [0, 1]");
        }
        if (!std::isfinite(runner_up_margin) || !std::isfinite(mahalanobis_distance_sq) ||
            mahalanobis_distance_sq < 0.0f) {
            return Status::InvalidArgument("IdentityHypothesis margin/Mahalanobis distance invalid");
        }
        return Status::Ok();
    }
};

struct EntitySpatialState {
    EntityId entity_id{};
    TrackId active_track_id{};
    IdentityStatus identity_status{IdentityStatus::Provisional};
    FrameKey last_seen_frame{};
    bool has_known_pose{false};
    Transform3D T_world_from_object{};
    Covariance3D position_covariance{};
    MapRevisionId map_revision{};
};

struct SpatialEventRecord {
    uint64_t event_id{0};
    EntityId entity_id{};
    int64_t start_timestamp_ns{0};
    int64_t end_timestamp_ns{0};
    float confidence{0.0f};
    bool is_observed_fact{true};
    MapRevisionId map_revision{};
};

struct WorldStateSummary {
    uint32_t schema_version{kSpatialContractSchemaVersion};
    SessionId session_id{1};
    uint64_t world_revision{0};
    MapRevisionId map_revision{};
    PoseEstimate latest_pose{};
    uint32_t active_entity_count{0};

    [[nodiscard]] Status validate() const noexcept {
        if (schema_version != kSpatialContractSchemaVersion) {
            return Status::UnsupportedFormat("Unsupported WorldStateSummary schema_version");
        }
        if (!session_id.is_valid()) {
            return Status::InvalidArgument("WorldStateSummary session_id must be valid");
        }
        return Status::Ok();
    }
};

} // namespace stv::vision
