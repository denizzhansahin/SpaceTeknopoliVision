#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>
#include "stv/spatial/scene_graph.hpp"

namespace stv::spatial {

enum class PhysicalSourceCpp : uint8_t {
    MEASURED = 0,
    DERIVED = 1,
    PRIOR_MODEL = 2
};

enum class PlausibilityStatusCpp : uint8_t {
    PLAUSIBLE = 0,
    FLOATING_ANOMALY = 1,
    INTERPENETRATION_ANOMALY = 2,
    KINEMATIC_VIOLATION = 3,
    UNSTABLE_SUPPORT = 4
};

enum class PhysicalSupportRelationCpp : uint8_t {
    NONE = 0,
    SUPPORTED_BY = 1,
    RESTING_ON = 2,
    CONTAINED_IN = 3,
    HELD = 4,
    AIRBORNE = 5
};

struct GravityEstimateCpp {
    Vector3Cpp vector{0.0, 0.0, -9.81}; // m/s^2
    double confidence{1.0};
    PhysicalSourceCpp source{PhysicalSourceCpp::PRIOR_MODEL};

    Vector3Cpp up_vector() const {
        Vector3Cpp inv{-vector.x, -vector.y, -vector.z};
        return inv.normalized();
    }
};

struct PlaneModelCpp {
    Vector3Cpp normal{0.0, 0.0, 1.0};
    double d{0.0}; // ax + by + cz + d = 0
    double inlier_ratio{0.0};
    PhysicalSourceCpp source{PhysicalSourceCpp::DERIVED};

    bool is_gravity_aligned(const Vector3Cpp& up_vector = {0.0, 0.0, 1.0}, double max_tilt_rad = 0.2618) const {
        Vector3Cpp n_norm = normal.normalized();
        Vector3Cpp u_norm = up_vector.normalized();
        double cos_ang = n_norm.dot(u_norm);
        return cos_ang >= std::cos(max_tilt_rad);
    }

    double distance_to_point(const Vector3Cpp& pt) const {
        double n_norm = normal.norm();
        if (n_norm < 1e-12) return 0.0;
        return std::abs(normal.dot(pt) + d) / n_norm;
    }
};

struct KinematicsStateCpp {
    Vector3Cpp position{0.0, 0.0, 0.0};
    Vector3Cpp velocity{0.0, 0.0, 0.0};
    Vector3Cpp acceleration{0.0, 0.0, 0.0};
    double timestamp{0.0};
    bool is_held{false};
    PhysicalSourceCpp source{PhysicalSourceCpp::DERIVED};
};

struct InterpenetrationResultCpp {
    bool penetrates{false};
    double overlap_volume{0.0};
    Vector3Cpp overlap_extents{0.0, 0.0, 0.0};
};

struct SupportEvaluationCpp {
    PhysicalSupportRelationCpp relation{PhysicalSupportRelationCpp::NONE};
    double vertical_gap{0.0};
    double horizontal_overlap{0.0};
    PlausibilityStatusCpp status{PlausibilityStatusCpp::PLAUSIBLE};
    PhysicalSourceCpp source{PhysicalSourceCpp::DERIVED};
};

class PhysicsReasonerCpp {
public:
    PhysicsReasonerCpp() = default;

    // Zero-heap RANSAC plane fitting
    bool fit_support_plane_ransac(
        const Vector3Cpp* points,
        size_t count,
        int max_iterations,
        double distance_threshold,
        PlaneModelCpp& out_plane) const;

    // Rigid body bounding box non-interpenetration checking
    bool check_interpenetration(
        const BoundingBox3DCpp& box_a,
        const BoundingBox3DCpp& box_b,
        double tolerance_m,
        InterpenetrationResultCpp& out_res) const;

    // Kinematic continuity and velocity/acceleration plausibility
    bool check_kinematic_plausibility(
        const KinematicsStateCpp& prev,
        const KinematicsStateCpp& curr,
        double max_velocity,
        double max_accel,
        PlausibilityStatusCpp& out_status) const;

    // Support relation evaluation with held-vs-supported invariant enforcement
    bool evaluate_support(
        const BoundingBox3DCpp& obj_bbox,
        const KinematicsStateCpp& obj_kinematics,
        const SupportSurfaceCpp& surface,
        double max_gap,
        double min_overlap,
        SupportEvaluationCpp& out_eval) const;

    // Detect floating object anomaly
    bool detect_floating_anomaly(
        const BoundingBox3DCpp& obj_bbox,
        const KinematicsStateCpp& obj_kinematics,
        const SupportSurfaceCpp* surfaces,
        size_t surface_count,
        double float_clearance_threshold) const;
};

} // namespace stv::spatial
