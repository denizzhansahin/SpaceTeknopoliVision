// tests/cpp/test_spatial_physics_phase18.cpp
#include "test_framework.hpp"
#include "stv/spatial/physics_reasoner.hpp"

using namespace stv::spatial;

STV_TEST(SpatialPhysicsPhase18, GravityVectorAndUpOrientation) {
    GravityEstimateCpp grav;
    ASSERT_NEAR(grav.vector.x, 0.0, 1e-6);
    ASSERT_NEAR(grav.vector.y, 0.0, 1e-6);
    ASSERT_NEAR(grav.vector.z, -9.81, 1e-6);
    ASSERT_EQ(static_cast<uint8_t>(grav.source), static_cast<uint8_t>(PhysicalSourceCpp::PRIOR_MODEL));

    Vector3Cpp up = grav.up_vector();
    ASSERT_NEAR(up.x, 0.0, 1e-6);
    ASSERT_NEAR(up.y, 0.0, 1e-6);
    ASSERT_NEAR(up.z, 1.0, 1e-6);
}

STV_TEST(SpatialPhysicsPhase18, RansacSupportPlaneEstimation) {
    PhysicsReasonerCpp reasoner;

    // Create 20 planar points on table surface at z = 0.80 m
    Vector3Cpp points[25];
    for (int i = 0; i < 20; ++i) {
        double px = -0.5 + 0.05 * (i % 5);
        double py = -0.5 + 0.05 * (i / 5);
        double pz = 0.80;
        points[i] = {px, py, pz};
    }
    // Add 5 outlier points
    points[20] = {0.0, 0.0, 2.5};
    points[21] = {0.5, 0.5, -0.2};
    points[22] = {-0.5, 0.2, 1.9};
    points[23] = {0.1, -0.4, 0.1};
    points[24] = {-0.2, 0.3, 3.0};

    PlaneModelCpp fitted_plane;
    bool success = reasoner.fit_support_plane_ransac(points, 25, 100, 0.02, fitted_plane);

    ASSERT_TRUE(success);
    ASSERT_TRUE(fitted_plane.inlier_ratio >= 0.75); // at least 20/25 inliers
    ASSERT_TRUE(fitted_plane.is_gravity_aligned());
    ASSERT_NEAR(std::abs(fitted_plane.normal.z), 1.0, 0.05);
    ASSERT_NEAR(fitted_plane.d, -0.80, 0.05);
}

STV_TEST(SpatialPhysicsPhase18, RigidBodyInterpenetration) {
    PhysicsReasonerCpp reasoner;

    // Box A: center (0, 0, 0.5), extents (1, 1, 1) -> z in [0, 1], x in [-0.5, 0.5], y in [-0.5, 0.5]
    BoundingBox3DCpp box_a;
    box_a.center = {0.0, 0.0, 0.5};
    box_a.extents = {1.0, 1.0, 1.0};

    // Box B: disjoint, center (2.0, 0, 0.5), extents (1, 1, 1)
    BoundingBox3DCpp box_b_disjoint;
    box_b_disjoint.center = {2.0, 0.0, 0.5};
    box_b_disjoint.extents = {1.0, 1.0, 1.0};

    InterpenetrationResultCpp res_disjoint;
    bool pen_disjoint = reasoner.check_interpenetration(box_a, box_b_disjoint, 0.01, res_disjoint);
    ASSERT_FALSE(pen_disjoint);
    ASSERT_FALSE(res_disjoint.penetrates);
    ASSERT_NEAR(res_disjoint.overlap_volume, 0.0, 1e-6);

    // Box C: penetrating box A by 0.2m in x, full overlap in y, z
    // center (0.8, 0, 0.5), extents (1, 1, 1) -> x in [0.3, 1.3]
    // Overlap in x: [0.3, 0.5] -> dx = 0.2 m. dy = 1.0 m, dz = 1.0 m. Overlap volume = 0.2 m^3
    BoundingBox3DCpp box_c_penetrating;
    box_c_penetrating.center = {0.8, 0.0, 0.5};
    box_c_penetrating.extents = {1.0, 1.0, 1.0};

    InterpenetrationResultCpp res_pen;
    bool pen_true = reasoner.check_interpenetration(box_a, box_c_penetrating, 0.01, res_pen);
    ASSERT_TRUE(pen_true);
    ASSERT_TRUE(res_pen.penetrates);
    ASSERT_NEAR(res_pen.overlap_volume, 0.20, 1e-4);
    ASSERT_NEAR(res_pen.overlap_extents.x, 0.20, 1e-4);
}

STV_TEST(SpatialPhysicsPhase18, KinematicPlausibilityAndBounds) {
    PhysicsReasonerCpp reasoner;

    KinematicsStateCpp state_0;
    state_0.position = {1.0, 2.0, 0.5};
    state_0.velocity = {0.1, 0.0, 0.0};
    state_0.timestamp = 10.0;

    // 1. Plausible motion: 0.05m move in 0.1s -> velocity = 0.5 m/s <= max 2.0 m/s
    KinematicsStateCpp state_plausible;
    state_plausible.position = {1.05, 2.0, 0.5};
    state_plausible.velocity = {0.5, 0.0, 0.0};
    state_plausible.timestamp = 10.1;

    PlausibilityStatusCpp status_ok;
    bool ok = reasoner.check_kinematic_plausibility(state_0, state_plausible, 2.0, 10.0, status_ok);
    ASSERT_TRUE(ok);
    ASSERT_EQ(static_cast<uint8_t>(status_ok), static_cast<uint8_t>(PlausibilityStatusCpp::PLAUSIBLE));

    // 2. Impossible jump: 5.0m move in 0.1s -> velocity = 50.0 m/s > max 2.0 m/s
    KinematicsStateCpp state_jump;
    state_jump.position = {6.0, 2.0, 0.5};
    state_jump.velocity = {50.0, 0.0, 0.0};
    state_jump.timestamp = 10.1;

    PlausibilityStatusCpp status_viol;
    bool viol = reasoner.check_kinematic_plausibility(state_0, state_jump, 2.0, 10.0, status_viol);
    ASSERT_FALSE(viol);
    ASSERT_EQ(static_cast<uint8_t>(status_viol), static_cast<uint8_t>(PlausibilityStatusCpp::KINEMATIC_VIOLATION));
}

STV_TEST(SpatialPhysicsPhase18, HeldVsSupportedInvariant) {
    PhysicsReasonerCpp reasoner;

    SupportSurfaceCpp table;
    table.center = {0.0, 0.0, 0.75};
    table.normal = {0.0, 0.0, 1.0};
    table.extent_x = 1.2;
    table.extent_y = 0.8;

    // Resting object on table: bottom at z = 0.75, center at z = 0.80, height = 0.10
    BoundingBox3DCpp cup_on_table;
    cup_on_table.center = {0.0, 0.0, 0.80};
    cup_on_table.extents = {0.10, 0.10, 0.10}; // min_z = 0.75

    KinematicsStateCpp stationary_cup;
    stationary_cup.is_held = false;
    stationary_cup.velocity = {0.0, 0.0, 0.0};

    SupportEvaluationCpp eval_table;
    bool supported = reasoner.evaluate_support(cup_on_table, stationary_cup, table, 0.03, 0.10, eval_table);
    ASSERT_TRUE(supported);
    ASSERT_EQ(static_cast<uint8_t>(eval_table.relation), static_cast<uint8_t>(PhysicalSupportRelationCpp::SUPPORTED_BY));
    ASSERT_NEAR(eval_table.vertical_gap, 0.0, 1e-4);

    // INVARIANT TEST: Same position or near table, but is_held == true (e.g. user holding cup over table)
    KinematicsStateCpp held_cup;
    held_cup.is_held = true;
    held_cup.velocity = {0.05, 0.02, 0.0};

    SupportEvaluationCpp eval_held;
    reasoner.evaluate_support(cup_on_table, held_cup, table, 0.03, 0.10, eval_held);
    // MUST NOT be forced onto table!
    ASSERT_EQ(static_cast<uint8_t>(eval_held.relation), static_cast<uint8_t>(PhysicalSupportRelationCpp::HELD));
    ASSERT_EQ(static_cast<uint8_t>(eval_held.status), static_cast<uint8_t>(PlausibilityStatusCpp::PLAUSIBLE));
}

STV_TEST(SpatialPhysicsPhase18, FloatingAnomalyDetection) {
    PhysicsReasonerCpp reasoner;

    SupportSurfaceCpp table;
    table.center = {0.0, 0.0, 0.75};
    table.normal = {0.0, 0.0, 1.0};
    table.extent_x = 1.5;
    table.extent_y = 1.0;

    // 1. Floating anomaly: Object floating 40 cm above table with 0 velocity and not held
    BoundingBox3DCpp floating_box;
    floating_box.center = {0.0, 0.0, 1.25};
    floating_box.extents = {0.2, 0.2, 0.2}; // min_z = 1.15 -> gap = 1.15 - 0.75 = 0.40m

    KinematicsStateCpp stationary_state;
    stationary_state.is_held = false;
    stationary_state.velocity = {0.0, 0.0, 0.0};

    bool is_floating = reasoner.detect_floating_anomaly(floating_box, stationary_state, &table, 1, 0.10);
    ASSERT_TRUE(is_floating);

    // 2. Properly resting object: gap = 0.01m <= 0.10m threshold
    BoundingBox3DCpp resting_box;
    resting_box.center = {0.0, 0.0, 0.85};
    resting_box.extents = {0.2, 0.2, 0.2}; // min_z = 0.75 -> gap = 0.00m

    bool is_resting_floating = reasoner.detect_floating_anomaly(resting_box, stationary_state, &table, 1, 0.10);
    ASSERT_FALSE(is_resting_floating);

    // 3. Held object at same high altitude: MUST NOT be flagged as floating anomaly
    KinematicsStateCpp held_state;
    held_state.is_held = true;
    held_state.velocity = {0.0, 0.0, 0.0};

    bool is_held_floating = reasoner.detect_floating_anomaly(floating_box, held_state, &table, 1, 0.10);
    ASSERT_FALSE(is_held_floating);
}
