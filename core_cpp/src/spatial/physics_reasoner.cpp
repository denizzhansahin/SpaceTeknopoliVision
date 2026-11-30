#include "stv/spatial/physics_reasoner.hpp"
#include <cmath>
#include <algorithm>

namespace stv::spatial {

static inline Vector3Cpp cross_product(const Vector3Cpp& a, const Vector3Cpp& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

bool PhysicsReasonerCpp::fit_support_plane_ransac(
    const Vector3Cpp* points,
    size_t count,
    int max_iterations,
    double distance_threshold,
    PlaneModelCpp& out_plane) const {
    if (!points || count < 3 || distance_threshold <= 0.0) {
        return false;
    }

    size_t best_inliers = 0;
    PlaneModelCpp best_plane;

    // Linear Congruential Generator for deterministic, zero-heap sampling
    uint32_t rng_state = 123456789u;
    auto next_rand = [&rng_state]() -> uint32_t {
        rng_state = rng_state * 1664525u + 1013904223u;
        return rng_state;
    };

    int iters = (max_iterations > 0) ? max_iterations : 100;

    for (int iter = 0; iter < iters; ++iter) {
        size_t idx1 = next_rand() % count;
        size_t idx2 = next_rand() % count;
        size_t idx3 = next_rand() % count;

        if (idx1 == idx2 || idx1 == idx3 || idx2 == idx3) {
            continue;
        }

        const Vector3Cpp& p1 = points[idx1];
        const Vector3Cpp& p2 = points[idx2];
        const Vector3Cpp& p3 = points[idx3];

        Vector3Cpp v12 = p2 - p1;
        Vector3Cpp v13 = p3 - p1;

        Vector3Cpp normal = cross_product(v12, v13);
        double n_norm = normal.norm();
        if (n_norm < 1e-7) {
            continue; // Degenerate collinear points
        }

        normal = normal * (1.0 / n_norm);
        // Canonicalize normal to point roughly upward (+Z)
        if (normal.z < 0.0) {
            normal = normal * -1.0;
        }

        double d = -(normal.dot(p1));

        size_t current_inliers = 0;
        for (size_t i = 0; i < count; ++i) {
            double dist = std::abs(normal.dot(points[i]) + d);
            if (dist <= distance_threshold) {
                current_inliers++;
            }
        }

        if (current_inliers > best_inliers) {
            best_inliers = current_inliers;
            best_plane.normal = normal;
            best_plane.d = d;
            best_plane.inlier_ratio = static_cast<double>(best_inliers) / static_cast<double>(count);
            best_plane.source = PhysicalSourceCpp::DERIVED;
        }
    }

    if (best_inliers >= 3) {
        out_plane = best_plane;
        return true;
    }
    return false;
}

bool PhysicsReasonerCpp::check_interpenetration(
    const BoundingBox3DCpp& box_a,
    const BoundingBox3DCpp& box_b,
    double tolerance_m,
    InterpenetrationResultCpp& out_res) const {
    double min_x = std::max(box_a.min_x(), box_b.min_x());
    double max_x = std::min(box_a.max_x(), box_b.max_x());
    double min_y = std::max(box_a.min_y(), box_b.min_y());
    double max_y = std::min(box_a.max_y(), box_b.max_y());
    double min_z = std::max(box_a.min_z(), box_b.min_z());
    double max_z = std::min(box_a.max_z(), box_b.max_z());

    double dx = max_x - min_x;
    double dy = max_y - min_y;
    double dz = max_z - min_z;

    if (dx > tolerance_m && dy > tolerance_m && dz > tolerance_m) {
        out_res.penetrates = true;
        out_res.overlap_volume = dx * dy * dz;
        out_res.overlap_extents = {dx, dy, dz};
        return true;
    }

    out_res.penetrates = false;
    out_res.overlap_volume = 0.0;
    out_res.overlap_extents = {0.0, 0.0, 0.0};
    return false;
}

bool PhysicsReasonerCpp::check_kinematic_plausibility(
    const KinematicsStateCpp& prev,
    const KinematicsStateCpp& curr,
    double max_velocity,
    double max_accel,
    PlausibilityStatusCpp& out_status) const {
    double dt = curr.timestamp - prev.timestamp;
    if (dt <= 1e-6) {
        out_status = PlausibilityStatusCpp::PLAUSIBLE;
        return true;
    }

    Vector3Cpp dp = curr.position - prev.position;
    double measured_vel = dp.norm() / dt;

    if (measured_vel > max_velocity) {
        out_status = PlausibilityStatusCpp::KINEMATIC_VIOLATION;
        return false;
    }

    double v_prev = prev.velocity.norm();
    double v_curr = curr.velocity.norm();
    double accel = std::abs(v_curr - v_prev) / dt;

    if (accel > max_accel) {
        out_status = PlausibilityStatusCpp::KINEMATIC_VIOLATION;
        return false;
    }

    out_status = PlausibilityStatusCpp::PLAUSIBLE;
    return true;
}

bool PhysicsReasonerCpp::evaluate_support(
    const BoundingBox3DCpp& obj_bbox,
    const KinematicsStateCpp& obj_kinematics,
    const SupportSurfaceCpp& surface,
    double max_gap,
    double min_overlap,
    SupportEvaluationCpp& out_eval) const {
    // 1. Critical Invariant: Held objects must never be falsely forced onto a table
    if (obj_kinematics.is_held) {
        out_eval.relation = PhysicalSupportRelationCpp::HELD;
        out_eval.status = PlausibilityStatusCpp::PLAUSIBLE;
        out_eval.vertical_gap = obj_bbox.min_z() - surface.center.z;
        out_eval.horizontal_overlap = 0.0;
        out_eval.source = PhysicalSourceCpp::DERIVED;
        return true;
    }

    // 2. Kinematic motion check: If object is moving rapidly, it is airborne
    if (obj_kinematics.velocity.norm() > 0.35) {
        out_eval.relation = PhysicalSupportRelationCpp::AIRBORNE;
        out_eval.status = PlausibilityStatusCpp::PLAUSIBLE;
        out_eval.vertical_gap = obj_bbox.min_z() - surface.center.z;
        out_eval.horizontal_overlap = 0.0;
        out_eval.source = PhysicalSourceCpp::DERIVED;
        return true;
    }

    // 3. Gravity alignment check of surface normal
    if (!surface.is_gravity_aligned()) {
        out_eval.relation = PhysicalSupportRelationCpp::NONE;
        out_eval.status = PlausibilityStatusCpp::UNSTABLE_SUPPORT;
        out_eval.vertical_gap = obj_bbox.min_z() - surface.center.z;
        out_eval.horizontal_overlap = 0.0;
        out_eval.source = PhysicalSourceCpp::DERIVED;
        return false;
    }

    // 4. Vertical gap calculation
    double obj_bottom_z = obj_bbox.min_z();
    double surf_z = surface.center.z;
    double gap = obj_bottom_z - surf_z;
    out_eval.vertical_gap = gap;

    // 5. 2D horizontal overlap calculation
    double surf_min_x = surface.center.x - surface.extent_x * 0.5;
    double surf_max_x = surface.center.x + surface.extent_x * 0.5;
    double surf_min_y = surface.center.y - surface.extent_y * 0.5;
    double surf_max_y = surface.center.y + surface.extent_y * 0.5;

    double inter_min_x = std::max(obj_bbox.min_x(), surf_min_x);
    double inter_max_x = std::min(obj_bbox.max_x(), surf_max_x);
    double inter_min_y = std::max(obj_bbox.min_y(), surf_min_y);
    double inter_max_y = std::min(obj_bbox.max_y(), surf_max_y);

    double inter_w = std::max(0.0, inter_max_x - inter_min_x);
    double inter_h = std::max(0.0, inter_max_y - inter_min_y);
    double inter_area = inter_w * inter_h;

    double obj_area = obj_bbox.extents.x * obj_bbox.extents.y;
    double overlap_ratio = (obj_area > 1e-9) ? (inter_area / obj_area) : 0.0;
    out_eval.horizontal_overlap = overlap_ratio;

    // Plausibility contact criteria
    if (gap >= -0.05 && gap <= max_gap && overlap_ratio >= min_overlap) {
        out_eval.relation = PhysicalSupportRelationCpp::SUPPORTED_BY;
        out_eval.status = PlausibilityStatusCpp::PLAUSIBLE;
        out_eval.source = PhysicalSourceCpp::DERIVED;
        return true;
    } else if (gap > max_gap && overlap_ratio >= min_overlap) {
        out_eval.relation = PhysicalSupportRelationCpp::AIRBORNE;
        out_eval.status = PlausibilityStatusCpp::FLOATING_ANOMALY;
        out_eval.source = PhysicalSourceCpp::DERIVED;
        return false;
    }

    out_eval.relation = PhysicalSupportRelationCpp::NONE;
    out_eval.status = PlausibilityStatusCpp::PLAUSIBLE;
    out_eval.source = PhysicalSourceCpp::DERIVED;
    return false;
}

bool PhysicsReasonerCpp::detect_floating_anomaly(
    const BoundingBox3DCpp& obj_bbox,
    const KinematicsStateCpp& obj_kinematics,
    const SupportSurfaceCpp* surfaces,
    size_t surface_count,
    double float_clearance_threshold) const {
    if (obj_kinematics.is_held || obj_kinematics.velocity.norm() > 0.1) {
        return false; // Handled or actively thrown/moving objects are not static floating anomalies
    }

    double obj_bottom_z = obj_bbox.min_z();
    double min_positive_gap = 1e9;
    bool found_surface_below = false;

    for (size_t i = 0; i < surface_count; ++i) {
        const auto& surf = surfaces[i];
        if (!surf.is_gravity_aligned()) continue;

        double surf_min_x = surf.center.x - surf.extent_x * 0.5;
        double surf_max_x = surf.center.x + surf.extent_x * 0.5;
        double surf_min_y = surf.center.y - surf.extent_y * 0.5;
        double surf_max_y = surf.center.y + surf.extent_y * 0.5;

        // Check if object footprint intersects surface footprint
        if (obj_bbox.max_x() > surf_min_x && obj_bbox.min_x() < surf_max_x &&
            obj_bbox.max_y() > surf_min_y && obj_bbox.min_y() < surf_max_y) {
            double gap = obj_bottom_z - surf.center.z;
            if (gap >= 0.0 && gap < min_positive_gap) {
                min_positive_gap = gap;
                found_surface_below = true;
            }
        }
    }

    // If there is a surface below but the gap is greater than clearance threshold, or no surface below at all
    if (!found_surface_below || min_positive_gap > float_clearance_threshold) {
        return true; // Detected floating anomaly
    }

    return false;
}

} // namespace stv::spatial
