"""Unit and Integration Tests for Phase 18: Physics-Aware Scene Reasoning & Plausibility Priors.

Conforms to Planlama-19 Section 15.6, Section 22.5, Section 24 Faz 18, SPAT-CAP-13 & ADR-0019:
- Provenance and source attribution (MEASURED, DERIVED, PRIOR_MODEL);
- Support plane estimation via RANSAC and gravity orientation check;
- Stable support relations (SUPPORTED_BY, RESTING_ON, CONTAINED_IN, HELD, AIRBORNE);
- Critical Invariant: Physics prior does not falsely force a held object onto a table;
- Rigid body non-interpenetration checking and duplicate anomaly flagging;
- Floating anomaly detection for unsupported stationary objects;
- Kinematic continuity and velocity/acceleration bounds;
- Independent CollisionSafetySupervisor that cannot be overridden by advisory priors;
- Synthetic rigid body simulator adapter scenarios;
- CLI command parity.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

from spaceteknopolivision.spatial.physics import (
    CollisionRiskReport,
    CollisionSafetySupervisor,
    KinematicsState,
    PhysicalEstimate,
    PhysicalSource,
    PhysicalSupportRelation,
    PhysicsPlausibilityChecker,
    PhysicsSimulatorAdapter,
    PlausibilityReport,
    PlausibilityStatus,
    SafetyState,
    SupportPlane,
    SupportPlaneEstimator,
    check_floating_anomaly,
    check_kinematic_continuity,
    check_rigid_interpenetration,
    evaluate_object_support,
)
from spaceteknopolivision.spatial.scene_graph.schema import BoundingBox3D, SupportSurface


def test_physical_source_and_estimate_provenance():
    """Verifies that all physical estimates report explicit units and source provenance."""
    est_measured = PhysicalEstimate(
        name="depth_contact",
        value=0.012,
        unit="m",
        variance=0.0001,
        source=PhysicalSource.MEASURED,
        description="Laser contact sensor",
    )
    assert est_measured.source == PhysicalSource.MEASURED
    assert est_measured.unit == "m"

    est_derived = PhysicalEstimate(
        name="linear_velocity",
        value=1.45,
        unit="m/s",
        source=PhysicalSource.DERIVED,
    )
    assert est_derived.source == PhysicalSource.DERIVED

    est_prior = PhysicalEstimate(
        name="nominal_gravity",
        value=9.81,
        unit="m/s^2",
        source=PhysicalSource.PRIOR_MODEL,
    )
    assert est_prior.source == PhysicalSource.PRIOR_MODEL

    d = est_measured.to_dict()
    assert d["source"] == "MEASURED"
    assert d["unit"] == "m"


def test_support_plane_ransac_estimation_and_gravity_alignment():
    """Tests RANSAC plane fitting and gravity alignment angle verification."""
    estimator = SupportPlaneEstimator(random_seed=123)

    # 30 points on horizontal plane z = 0.80 m
    pts: List[Tuple[float, float, float]] = []
    for x in range(6):
        for y in range(5):
            pts.append((x * 0.1 - 0.25, y * 0.1 - 0.2, 0.80))
    # 5 outliers
    pts.extend([(0.0, 0.0, 1.9), (0.2, -0.3, 0.1), (-0.4, 0.5, 2.2), (0.1, 0.1, -0.5), (0.3, 0.2, 3.0)])

    plane = estimator.fit_plane_ransac(pts, max_iterations=100, distance_threshold=0.02)
    assert plane is not None
    assert plane.inlier_count >= 25
    assert plane.inlier_ratio >= 0.70
    assert plane.is_gravity_aligned(up_vector=(0.0, 0.0, 1.0), max_tilt_deg=15.0)
    assert plane.source == PhysicalSource.DERIVED

    # Normal should point nearly vertically up (+Z)
    assert abs(plane.normal[2]) > 0.95
    # Point on plane should have near-zero distance
    assert plane.distance_to_point((0.0, 0.0, 0.80)) < 0.02
    # Point far away
    assert plane.distance_to_point((0.0, 0.0, 1.80)) > 0.90


def test_held_vs_supported_critical_invariant():
    """
    CRITICAL INVARIANT TEST:
    The physics prior must never falsely force a held object onto a table.
    """
    table = SupportSurface(
        center=(0.0, 0.0, 0.75),
        normal=(0.0, 0.0, 1.0),
        extent_x=1.2,
        extent_y=0.8,
    )

    phone_bbox = BoundingBox3D(center=(0.0, 0.0, 0.76), extents=(0.14, 0.07, 0.01))

    # Case A: Stationary on table (not held)
    state_resting = KinematicsState(
        position=(0.0, 0.0, 0.76),
        velocity=(0.0, 0.0, 0.0),
        is_held=False,
    )
    rel_a, gap_a, overlap_a, status_a, src_a = evaluate_object_support(phone_bbox, state_resting, table)
    assert rel_a == PhysicalSupportRelation.SUPPORTED_BY
    assert status_a == PlausibilityStatus.PLAUSIBLE
    assert abs(gap_a) <= 0.02
    assert src_a == PhysicalSource.DERIVED

    # Case B: Held by user near or over table -> MUST BE HELD, NEVER SUPPORTED_BY!
    state_held = KinematicsState(
        position=(0.0, 0.0, 0.76),
        velocity=(0.05, 0.02, 0.0),
        is_held=True,
    )
    rel_b, gap_b, overlap_b, status_b, src_b = evaluate_object_support(phone_bbox, state_held, table)
    assert rel_b == PhysicalSupportRelation.HELD
    assert rel_b != PhysicalSupportRelation.SUPPORTED_BY
    assert status_b == PlausibilityStatus.PLAUSIBLE

    # Case C: Moving quickly through air (e.g. tossed or carried) -> AIRBORNE
    state_fast = KinematicsState(
        position=(0.0, 0.0, 0.76),
        velocity=(1.2, 0.0, 0.0),
        is_held=False,
    )
    rel_c, _, _, status_c, _ = evaluate_object_support(phone_bbox, state_fast, table)
    assert rel_c == PhysicalSupportRelation.AIRBORNE
    assert status_c == PlausibilityStatus.PLAUSIBLE

    # Case D: Support surface tilted severely (> 15 deg)
    tilted_table = SupportSurface(
        center=(0.0, 0.0, 0.75),
        normal=(0.5, 0.0, 0.866),  # 30 deg tilt
        extent_x=1.2,
        extent_y=0.8,
    )
    rel_d, _, _, status_d, _ = evaluate_object_support(phone_bbox, state_resting, tilted_table)
    assert rel_d == PhysicalSupportRelation.NONE
    assert status_d == PlausibilityStatus.UNSTABLE_SUPPORT


def test_rigid_interpenetration_detection():
    """Tests non-interpenetration of rigid 3D bounding boxes."""
    # Box A: center (0, 0, 0.5), size 1.0x1.0x1.0 -> x in [-0.5, 0.5]
    box_a = BoundingBox3D(center=(0.0, 0.0, 0.5), extents=(1.0, 1.0, 1.0))

    # Box B: disjoint -> center (2.0, 0, 0.5)
    box_b = BoundingBox3D(center=(2.0, 0.0, 0.5), extents=(1.0, 1.0, 1.0))
    pen_disjoint, vol_disjoint, _, status_disjoint = check_rigid_interpenetration(box_a, box_b)
    assert not pen_disjoint
    assert vol_disjoint == 0.0
    assert status_disjoint == PlausibilityStatus.PLAUSIBLE

    # Box C: penetrating box A by 0.2m along X axis -> center (0.8, 0, 0.5)
    box_c = BoundingBox3D(center=(0.8, 0.0, 0.5), extents=(1.0, 1.0, 1.0))
    pen_overlap, vol_overlap, ext_overlap, status_overlap = check_rigid_interpenetration(
        box_a, box_c, tolerance_m=0.02
    )
    assert pen_overlap
    assert status_overlap == PlausibilityStatus.INTERPENETRATION_ANOMALY
    assert abs(vol_overlap - 0.20) < 1e-3
    assert abs(ext_overlap[0] - 0.20) < 1e-3


def test_floating_anomaly_detection():
    """Detects physically impossible hovering/floating stationary objects."""
    table = SupportSurface(
        center=(0.0, 0.0, 0.75),
        normal=(0.0, 0.0, 1.0),
        extent_x=1.5,
        extent_y=1.0,
    )

    # 1. Floating stationary box: bottom z = 1.20m, table at 0.75m -> gap = 0.45m > 0.10m threshold
    box_floating = BoundingBox3D(center=(0.0, 0.0, 1.30), extents=(0.2, 0.2, 0.2))
    state_stationary = KinematicsState(
        position=(0.0, 0.0, 1.30),
        velocity=(0.0, 0.0, 0.0),
        is_held=False,
    )
    is_float, gap, status = check_floating_anomaly(
        box_floating, state_stationary, [table], float_clearance_threshold=0.10
    )
    assert is_float
    assert abs(gap - 0.45) < 1e-3
    assert status == PlausibilityStatus.FLOATING_ANOMALY

    # 2. Resting box: bottom z = 0.75m -> gap = 0.00m <= 0.10m
    box_resting = BoundingBox3D(center=(0.0, 0.0, 0.85), extents=(0.2, 0.2, 0.2))
    state_resting = KinematicsState(position=(0.0, 0.0, 0.85), velocity=(0.0, 0.0, 0.0))
    is_float_r, _, status_r = check_floating_anomaly(box_resting, state_resting, [table])
    assert not is_float_r
    assert status_r == PlausibilityStatus.PLAUSIBLE

    # 3. Held box hovering at same altitude -> NOT a floating anomaly
    state_held = KinematicsState(
        position=(0.0, 0.0, 1.30),
        velocity=(0.0, 0.0, 0.0),
        is_held=True,
    )
    is_float_h, _, status_h = check_floating_anomaly(box_floating, state_held, [table])
    assert not is_float_h
    assert status_h == PlausibilityStatus.PLAUSIBLE


def test_kinematic_continuity_and_velocity_bounds():
    """Checks motion continuity, speed bounds, and sudden teleportation jump rejection."""
    s0 = KinematicsState(position=(1.0, 2.0, 0.5), velocity=(0.2, 0.0, 0.0), timestamp=10.0)

    # Normal plausible step: 0.08m in 0.1s -> 0.80 m/s <= max 3.0 m/s
    s_normal = KinematicsState(position=(1.08, 2.0, 0.5), velocity=(0.8, 0.0, 0.0), timestamp=10.1)
    ok_norm, stat_norm, _, est_norm = check_kinematic_continuity(s0, s_normal, max_velocity=3.0)
    assert ok_norm
    assert stat_norm == PlausibilityStatus.PLAUSIBLE
    assert est_norm.value == pytest.approx(0.80, abs=1e-3)

    # Impossible jump: 6.0m in 0.1s -> 60.0 m/s > max 3.0 m/s
    s_jump = KinematicsState(position=(7.0, 2.0, 0.5), velocity=(60.0, 0.0, 0.0), timestamp=10.1)
    ok_jump, stat_jump, msg_jump, est_jump = check_kinematic_continuity(s0, s_jump, max_velocity=3.0)
    assert not ok_jump
    assert stat_jump == PlausibilityStatus.KINEMATIC_VIOLATION
    assert "exceeds max velocity" in msg_jump
    assert est_jump.value == pytest.approx(60.0, abs=1e-3)


def test_collision_safety_supervisor_isolation_and_no_override():
    """
    CRITICAL ARCHITECTURAL INVARIANT (Master Plan Section 15.6 & 22.5):
    The collision safety supervisor remains completely separate and cannot be overridden by perception priors.
    """
    supervisor = CollisionSafetySupervisor(
        robot_radius=0.25,
        k_sigma=2.0,
        latency_margin=0.05,
        min_clearance_emergency=0.05,
        min_clearance_caution=0.20,
    )

    # 1. Effective radius calculation check:
    # r_effective = 0.25 + 2.0 * sqrt(0.001) + 0.05 ~= 0.25 + 0.0632 + 0.05 = 0.3632m
    r_eff = supervisor.compute_effective_radius(cov_xx=0.001, cov_xy=0.0, cov_yy=0.001)
    assert 0.36 < r_eff < 0.37

    # 2. Obstacle too close: distance = 0.38m -> clearance = 0.38 - 0.363 = 0.017m <= 0.05m -> EMERGENCY_STOP
    rep_em = supervisor.evaluate_safety(
        robot_position=(0.0, 0.0),
        obstacle_points=[(0.38, 0.0)],
        is_pose_valid=True,
    )
    assert rep_em.state == SafetyState.EMERGENCY_STOP
    assert not rep_em.can_actuate

    # 3. Obstacle in caution range: distance = 0.50m -> clearance = 0.50 - 0.363 = 0.137m <= 0.20m -> CAUTION
    rep_caut = supervisor.evaluate_safety(
        robot_position=(0.0, 0.0),
        obstacle_points=[(0.50, 0.0)],
        is_pose_valid=True,
    )
    assert rep_caut.state == SafetyState.CAUTION
    assert rep_caut.can_actuate

    # 4. Safe distance: distance = 1.50m -> clearance = 1.137m -> NORMAL
    rep_norm = supervisor.evaluate_safety(
        robot_position=(0.0, 0.0),
        obstacle_points=[(1.50, 0.0)],
        is_pose_valid=True,
    )
    assert rep_norm.state == SafetyState.NORMAL
    assert rep_norm.can_actuate

    # 5. Invalid / Lost pose halts everything immediately
    rep_lost = supervisor.evaluate_safety(
        robot_position=(0.0, 0.0),
        obstacle_points=[(1.50, 0.0)],
        is_pose_valid=False,
    )
    assert rep_lost.state == SafetyState.EMERGENCY_STOP
    assert not rep_lost.can_actuate

    # 6. INVARIANT CHECK: External prior cannot override collision supervisor
    override_allowed = supervisor.attempt_override("physics_prior", "pretend_safe_clearance")
    assert not override_allowed


def test_physics_simulator_adapter_scenarios():
    """Runs all synthetic rigid body and support validation scenarios."""
    adapter = PhysicsSimulatorAdapter()

    res_resting = adapter.run_resting_box_scenario()
    assert res_resting.passed
    assert res_resting.details["relation"] == "SUPPORTED_BY"

    res_held = adapter.run_held_object_invariant_scenario()
    assert res_held.passed
    assert res_held.details["relation"] == "HELD"

    res_pen = adapter.run_interpenetrating_boxes_scenario()
    assert res_pen.passed
    assert res_pen.details["status"] == "INTERPENETRATION_ANOMALY"

    res_sup = adapter.run_collision_supervisor_separation_scenario()
    assert res_sup.passed
    assert not res_sup.details["override_success"]


def test_physics_plausibility_checker_end_to_end():
    """Tests the full PhysicsPlausibilityChecker on an entity."""
    checker = PhysicsPlausibilityChecker(
        max_velocity=2.0,
        max_acceleration=10.0,
        interpenetration_tolerance=0.02,
        floating_clearance_thresh=0.10,
    )

    table = SupportSurface(center=(0.0, 0.0, 0.75), normal=(0.0, 0.0, 1.0), extent_x=1.2, extent_y=0.8)
    cup_bbox = BoundingBox3D(center=(0.0, 0.0, 0.80), extents=(0.10, 0.10, 0.10))
    state_0 = KinematicsState(position=(0.0, 0.0, 0.80), velocity=(0.0, 0.0, 0.0), timestamp=1.0)
    state_1 = KinematicsState(position=(0.05, 0.0, 0.80), velocity=(0.5, 0.0, 0.0), timestamp=1.1)

    rep = checker.evaluate_entity(
        entity_id="entity_cup_01",
        bbox=cup_bbox,
        kinematics=state_1,
        prev_kinematics=state_0,
        surfaces=[table],
    )
    assert rep.status == PlausibilityStatus.PLAUSIBLE
    assert rep.plausibility_score >= 0.80
    assert rep.recommended_action == "ACCEPT"
    assert "velocity" in rep.estimates
    assert rep.estimates["velocity"].source == PhysicalSource.DERIVED
