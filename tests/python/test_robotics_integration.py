"""FAZ 20 — Robotics, localization and system integration tests.

Covers all 10 FAZ 20 Roadmap milestones (20.1 through 20.10):
- 20.1 camera calibration / IMU / wheel odometry / VIO fusion interface
- 20.2 timestamp & synchronization contract + multi-sensor bundle alignment
- 20.3 camera/body/world coordinate frame transforms + SE(3) covariance propagation
- 20.4 latency budget, stage breakdown & worst-case execution time (WCET)
- 20.5/20.8 sensor loss, invalid/stale calibration, model timeout, safety stop & hysteresis
- 20.6 confidence-aware planner (no actuation from raw score alone, multi-frame & slew bounds)
- 20.7 hardware-in-the-loop (HIL) closed-loop deterministic simulation
- 20.9 long-run environmental/domain robustness (glare, blur, occlusion, sensor dropout)
- 20.10 application-specific pre-deployment safety & timing review + Engine/CLI/Artifacts
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import spaceteknopolivision as stv
from spaceteknopolivision.engine.vision_engine import VisionEngine
from spaceteknopolivision.geometry3d import CameraIntrinsics, Pose3D
from spaceteknopolivision.geometry3d.pose3d import Pose3D as _Pose3D
from spaceteknopolivision.robotics import (
    ApplicationDeploymentReviewer,
    ConfidenceAwarePlanner,
    HILClosedLoopSimulator,
    IMUSample,
    LatencyBudget,
    PerceptionObservation,
    RobotFrames,
    SafetyConfig,
    SafetyMonitor,
    SafetyState,
    SensorSample,
    SensorSynchronizer,
    StageLatencyBreakdown,
    VisualInertialOdometryInterface,
    WheelOdometrySample,
    run_robotics_benchmarks,
)


# ---------------------------------------------------------------------------
# 20.1 Camera calibration interface
# ---------------------------------------------------------------------------
def test_camera_intrinsics_projection_roundtrip():
    K = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    pt3d = np.array([1.0, 2.0, 10.0])
    pix, valid = K.project(pt3d)
    assert valid is True
    u, v = pix
    assert np.isclose(u, 320.0 + 600.0 * 1.0 / 10.0, atol=1e-6)
    assert np.isclose(v, 240.0 + 600.0 * 2.0 / 10.0, atol=1e-6)
    # Unproject an image point back to a ray direction (depth 1.0).
    ray = K.unproject(np.array([u, v]), depth=1.0)
    assert ray.shape == (3,)
    assert np.linalg.norm(ray) > 0.0


# ---------------------------------------------------------------------------
# 20.2 Timestamp & synchronization contract
# ---------------------------------------------------------------------------
def test_sensor_synchronizer_monotonic_duplicate_drop():
    sync = SensorSynchronizer(max_backwards_tolerance_ns=0)
    assert sync.register(SensorSample("cam", 1000, None)) is True
    assert sync.register(SensorSample("cam", 1000, None)) is False  # duplicate
    assert sync.register(SensorSample("cam", 999, None)) is False    # out-of-order
    assert sync.register(SensorSample("cam", 2000, None)) is True
    assert sync.accepted["cam"] == 2
    assert sync.duplicates["cam"] == 1
    assert sync.dropped["cam"] == 1


def test_sensor_synchronizer_backwards_tolerance():
    sync = SensorSynchronizer(max_backwards_tolerance_ns=5)
    sync.register(SensorSample("imu", 1000, None))
    assert sync.register(SensorSample("imu", 998, None)) is True  # within jitter


# ---------------------------------------------------------------------------
# 20.3 Camera/body/world frame transforms
# ---------------------------------------------------------------------------
def test_robot_frames_transitive_transform():
    frames = RobotFrames()
    # camera -> body: pure translation +0.1 along X
    T_cb = Pose3D.from_rot_trans(np.eye(3), np.array([0.1, 0.0, 0.0]))
    # body -> world: translation +1.0 along X
    T_bw = Pose3D.from_rot_trans(np.eye(3), np.array([1.0, 0.0, 0.0]))
    frames.add_transform("camera", "body", T_cb)
    frames.add_transform("body", "world", T_bw)

    point_cam = np.array([0.0, 0.0, 0.0])
    point_world = frames.transform_point(point_cam, "camera", "world")
    assert np.allclose(point_world, [1.1, 0.0, 0.0], atol=1e-9)

    # Round-trip back to camera.
    back = frames.transform_point(point_world, "world", "camera")
    assert np.allclose(back, point_cam, atol=1e-9)


def test_robot_frames_inverse_direct():
    frames = RobotFrames()
    T = Pose3D.from_rot_trans(
        _Pose3D.from_quaternion(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)).rotation,
        np.array([0.5, 0.0, 0.0]),
    )
    frames.add_transform("a", "b", T)
    resolved = frames.resolve("b", "a")  # inverse path
    assert np.allclose(resolved.translation, [-0.5, 0.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# 20.4 Latency budget & WCET
# ---------------------------------------------------------------------------
def test_latency_budget_deadline_and_stats():
    budget = LatencyBudget(deadline_ms=10.0, safety_margin_ms=2.0)  # effective 8 ms
    assert budget.effective_deadline_ms == 8.0
    for _ in range(90):
        assert budget.record(5.0) is True
    for _ in range(10):
        assert budget.record(12.0) is False

    stats = budget.stats()
    assert stats.count == 100
    assert stats.missed_deadlines == 10
    assert stats.max_ms == 12.0
    assert stats.p50_ms == 5.0
    assert stats.p95_ms == 12.0
    assert abs(stats.deadline_met_ratio - 0.90) < 1e-9


# ---------------------------------------------------------------------------
# 20.5 / 20.8 Sensor loss, stale calibration, model timeout, safety stop
# ---------------------------------------------------------------------------
class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_safety_monitor_state_transitions():
    clock = _FakeClock()
    monitor = SafetyMonitor(
        SafetyConfig(sensor_timeout_ms=500.0, max_stale_calibration_ms=10000.0, model_timeout_ms=1000.0),
        clock=clock,
    )
    monitor.note_sensor("cam")
    monitor.note_calibration()
    monitor.note_model()
    assert monitor.evaluate() == SafetyState.NOMINAL

    # Sensor loss -> DEGRADED
    clock.t += 0.8  # 800 ms > 500 ms sensor timeout
    assert monitor.evaluate() == SafetyState.DEGRADED

    # Model timeout -> SAFE_STOP (most severe, overrides degraded)
    clock.t += 0.4  # total 1.2 s > 1000 ms model timeout
    assert monitor.evaluate() == SafetyState.SAFE_STOP
    assert monitor.safe_stop() == "HOLD_ALL_ACTUATION"


def test_safety_monitor_stale_calibration():
    clock = _FakeClock()
    monitor = SafetyMonitor(SafetyConfig(model_timeout_ms=1e9), clock=clock)
    monitor.note_sensor("cam")
    monitor.note_calibration()
    monitor.note_model()
    clock.t += 20.0  # > 10 s calibration staleness
    assert monitor.evaluate() == SafetyState.DEGRADED


# ---------------------------------------------------------------------------
# 20.6 Confidence-aware planner (no actuation from raw score alone)
# ---------------------------------------------------------------------------
def test_planner_holds_on_low_confidence():
    planner = ConfidenceAwarePlanner(min_confidence=0.5, max_uncertainty=0.8, max_ood_score=0.7)
    obs = PerceptionObservation(score=0.4)
    cmd = planner.plan(obs, SafetyState.NOMINAL, requested_action="TRACK")
    assert cmd.authority_granted is False
    assert cmd.action == "HOLD"
    assert cmd.reason == "low_confidence"


def test_planner_holds_on_ood_and_uncertainty():
    planner = ConfidenceAwarePlanner(min_confidence=0.5, max_uncertainty=0.8, max_ood_score=0.7)
    assert planner.plan(PerceptionObservation(score=0.9, ood_score=0.9), SafetyState.NOMINAL).authority_granted is False
    assert planner.plan(PerceptionObservation(score=0.9, uncertainty=0.95), SafetyState.NOMINAL).authority_granted is False


def test_planner_holds_on_non_nominal_safety():
    planner = ConfidenceAwarePlanner()
    obs = PerceptionObservation(score=0.9)
    cmd = planner.plan(obs, SafetyState.DEGRADED)
    assert cmd.authority_granted is False
    assert cmd.reason == "safety_not_nominal"
    cmd_stop = planner.plan(obs, SafetyState.SAFE_STOP)
    assert cmd_stop.authority_granted is False
    assert cmd_stop.reason == "safe_stop_active"


def test_planner_allows_confident_nominal():
    planner = ConfidenceAwarePlanner(min_confidence=0.5)
    cmd = planner.plan(PerceptionObservation(score=0.88), SafetyState.NOMINAL, requested_action="TRACK")
    assert cmd.authority_granted is True
    assert cmd.action == "TRACK"


# ---------------------------------------------------------------------------
# 20.7 / 20.9 Hardware-in-the-loop simulated deterministic loop (soak)
# ---------------------------------------------------------------------------
def test_simulated_perception_control_loop_soak():
    """Deterministic HIL-style loop: perception -> safety -> planner, 2000 ticks."""
    clock = _FakeClock()
    monitor = SafetyMonitor(SafetyConfig(), clock=clock)
    planner = ConfidenceAwarePlanner(min_confidence=0.5)
    budget = LatencyBudget(deadline_ms=20.0)

    monitor.note_sensor("cam")
    monitor.note_calibration()

    actuations = 0
    holds = 0
    rng = np.random.default_rng(7)
    for tick in range(2000):
        clock.t += 0.01
        monitor.note_sensor("cam")
        monitor.note_model()
        safety = monitor.evaluate()

        score = float(rng.uniform(0.3, 0.95))
        obs = PerceptionObservation(score=score, uncertainty=0.1, ood_score=0.2)
        cmd = planner.plan(obs, safety, requested_action="TRACK")
        budget.record(5.0 + rng.uniform(0.0, 6.0))

        if cmd.authority_granted:
            actuations += 1
        else:
            holds += 1
        # Safety invariant: no actuation while not NOMINAL.
        if safety != SafetyState.NOMINAL:
            assert cmd.authority_granted is False

    stats = budget.stats()
    assert stats.count == 2000
    assert actuations > 0 and holds > 0
    assert stats.deadline_met_ratio > 0.0


# ===========================================================================
# Extended FAZ 20.1 – 20.10 Comprehensive Roadmap Verification Suite
# ===========================================================================


def test_vio_imu_odometry_and_calibration_health() -> None:
    """Roadmap 20.1: Verify camera calibration health audit, IMU strapdown integration, wheel odometry, and visual pose fusion."""
    K_good = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    rep_good = VisualInertialOdometryInterface.audit_calibration_health(K_good, reprojection_rmse_px=0.30)
    assert rep_good.is_valid is True
    assert rep_good.condition_number < 1e4

    # High reprojection error must be flagged invalid
    rep_bad = VisualInertialOdometryInterface.audit_calibration_health(K_good, reprojection_rmse_px=2.50, max_allowed_rmse_px=1.0)
    assert rep_bad.is_valid is False

    vio = VisualInertialOdometryInterface(gravity_world=(0.0, 0.0, 0.0))
    vio.integrate_imu(IMUSample(timestamp_ns=0, linear_acceleration=(1.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0)))
    pose_after_imu = vio.integrate_imu(
        IMUSample(timestamp_ns=1_000_000_000, linear_acceleration=(1.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0))
    )
    # 0.5 * a * t^2 = 0.5 * 1.0 * 1.0^2 = 0.5 m along X
    assert pose_after_imu.translation[0] == pytest.approx(0.5, abs=1e-6)

    # Wheel odometry step (+1.0 s at 2.0 m/s)
    vio2 = VisualInertialOdometryInterface()
    vio2.integrate_wheel_odometry(WheelOdometrySample(timestamp_ns=0, linear_velocity_m_s=2.0, yaw_rate_rad_s=0.0))
    pose_wheel = vio2.integrate_wheel_odometry(
        WheelOdometrySample(timestamp_ns=1_000_000_000, linear_velocity_m_s=2.0, yaw_rate_rad_s=0.0)
    )
    assert pose_wheel.translation[0] == pytest.approx(2.0, abs=1e-6)

    # Fuse visual measurement at X=2.10 m and verify covariance trace shrinks
    trace_before = float(np.trace(vio2.position_cov))
    fused = vio2.fuse_visual_pose(Pose3D.from_rot_trans(np.eye(3), np.array([2.10, 0.0, 0.0])))
    trace_after = float(np.trace(vio2.position_cov))
    assert 2.0 < fused.translation[0] <= 2.10
    assert trace_after < trace_before


def test_multi_sensor_bundle_alignment_and_skew_rejection() -> None:
    """Roadmap 20.2: Verify multi-sensor bundle alignment within nanosecond skew bounds and missing/skewed rejection."""
    sync = SensorSynchronizer(max_backwards_tolerance_ns=0)
    sync.register(SensorSample("camera", 100_000_000, {"frame": 1}))

    # Missing IMU sensor -> not synchronized
    bundle_missing = sync.align_bundle(required_sensors=("camera", "imu"), max_inter_sensor_skew_ns=5_000_000)
    assert bundle_missing.is_synchronized is False
    assert bundle_missing.status_reason == "MISSING_REQUIRED_SENSOR"
    assert "imu" in bundle_missing.missing_sensors

    # Add IMU within 2 ms skew -> synchronized
    sync.register(SensorSample("imu", 102_000_000, {"ax": 0.1}))
    bundle_ok = sync.align_bundle(required_sensors=("camera", "imu"), max_inter_sensor_skew_ns=5_000_000)
    assert bundle_ok.is_synchronized is True
    assert bundle_ok.max_skew_ns == 2_000_000
    assert bundle_ok.status_reason == "SYNCHRONIZED"

    # Advance IMU far ahead (25 ms skew > 5 ms limit) -> rejected
    sync.register(SensorSample("imu", 125_000_000, {"ax": 0.2}))
    bundle_skew = sync.align_bundle(required_sensors=("camera", "imu"), max_inter_sensor_skew_ns=5_000_000)
    assert bundle_skew.is_synchronized is False
    assert bundle_skew.status_reason == "INTER_SENSOR_SKEW_EXCEEDED"


def test_se3_covariance_propagation_and_pixel_to_world_projection() -> None:
    """Roadmap 20.3: Verify SE(3) 3x3 covariance propagation and pixel+depth unprojection to world frame."""
    frames = RobotFrames()
    # 90-degree rotation around Z from camera to body: X_body = -Y_cam, Y_body = X_cam
    R_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    frames.add_transform("camera", "body", Pose3D.from_rot_trans(R_z90, np.array([1.0, 0.0, 0.5])))
    frames.add_transform("body", "world", Pose3D.from_rot_trans(np.eye(3), np.array([10.0, 20.0, 0.0])))

    cov_cam = np.diag([0.04, 0.01, 0.09])
    stamped = frames.transform_point_with_covariance(
        point=np.array([0.0, 2.0, 0.0]),
        covariance_3x3=cov_cam,
        source="camera",
        destination="world",
        timestamp_ns=123456,
    )
    assert stamped.frame_id == "world"
    # X_body = -2.0 + 1.0 = -1.0 -> X_world = 9.0; Y_body = 0.0 -> Y_world = 20.0
    assert np.allclose(stamped.point, [9.0, 20.0, 0.5], atol=1e-9)
    # Variance along X_cam (0.04) rotates into Y_world, variance along Y_cam (0.01) rotates into X_world
    assert np.allclose(np.diag(stamped.covariance), [0.01, 0.04, 0.09], atol=1e-9)

    intrinsics = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    proj_world = frames.project_pixel_with_depth_to_frame(
        u=320.0,
        v=240.0,
        depth_m=4.0,
        intrinsics=intrinsics,
        camera_frame="camera",
        target_frame="world",
    )
    assert proj_world.frame_id == "world"
    assert np.all(np.linalg.eigvalsh(proj_world.covariance) > 0.0)


def test_stage_latency_breakdown_and_wcet_audit() -> None:
    """Roadmap 20.4: Verify multi-stage latency breakdown recording, WCET extraction, and streak tracking."""
    budget = LatencyBudget(deadline_ms=15.0, safety_margin_ms=2.0)  # effective 13.0 ms
    bd_ok = StageLatencyBreakdown(
        sensor_sync_ms=0.3,
        preprocess_ms=1.1,
        inference_ms=7.5,
        postprocess_3d_ms=0.8,
        safety_planner_ms=0.2,
    )
    assert budget.record_breakdown(bd_ok) is True

    bd_slow = StageLatencyBreakdown(
        sensor_sync_ms=0.5,
        preprocess_ms=1.8,
        inference_ms=11.0,
        postprocess_3d_ms=1.2,
        safety_planner_ms=0.3,
    )
    assert budget.record_breakdown(bd_slow) is False
    assert budget.record_breakdown(bd_slow) is False
    assert budget.record_breakdown(bd_ok) is True

    stats = budget.stats()
    assert stats.count == 4
    assert stats.missed_deadlines == 2
    assert stats.max_consecutive_misses == 2
    assert stats.jitter_std_ms > 0.0

    wcet = budget.stage_wcet_summary()
    assert wcet["inference_wcet_ms"] == pytest.approx(11.0, abs=1e-6)
    assert wcet["total_loop_wcet_ms"] == pytest.approx(14.8, abs=1e-6)


def test_invalid_calibration_and_recovery_hysteresis() -> None:
    """Roadmap 20.5 & 20.8: Verify corrupted calibration triggers DEGRADED and recovery hysteresis prevents chattering."""
    clock = _FakeClock()
    monitor = SafetyMonitor(
        SafetyConfig(
            sensor_timeout_ms=500.0,
            max_reprojection_rmse_px=1.0,
            recovery_hysteresis_ticks=3,
        ),
        clock=clock,
    )
    monitor.note_sensor("cam")
    monitor.note_model()
    monitor.note_calibration(is_valid=False, reprojection_rmse_px=3.5)
    assert monitor.evaluate() == SafetyState.DEGRADED
    assert SafetyMonitor.fallback_policy_for(SafetyState.DEGRADED).allow_autonomous_actuation is False

    # Restore valid calibration: requires 3 consecutive healthy evaluations to return to NOMINAL
    monitor.note_calibration(is_valid=True, reprojection_rmse_px=0.25)
    assert monitor.evaluate() == SafetyState.DEGRADED  # streak 1 < 3
    assert monitor.evaluate() == SafetyState.DEGRADED  # streak 2 < 3
    assert monitor.evaluate() == SafetyState.NOMINAL   # streak 3 >= 3


def test_planner_kinematic_slew_rate_and_multiframe_confirmation() -> None:
    """Roadmap 20.6: Verify planner requires multi-frame confirmation and bounds velocity & acceleration slew."""
    planner = ConfidenceAwarePlanner(
        min_confidence=0.60,
        min_consecutive_confirmations=2,
        max_linear_velocity_m_s=1.5,
        max_linear_slew_m_s2=0.4,
    )
    obs = PerceptionObservation(score=0.85, uncertainty=0.10, ood_score=0.10)

    # Frame 1: held for multi-frame confirmation
    cmd1 = planner.plan(obs, SafetyState.NOMINAL, requested_action="MOVE", parameters={"linear_velocity_m_s": 1.2})
    assert cmd1.authority_granted is False
    assert cmd1.reason == "awaiting_multi_frame_confirmation"

    # Frame 2: confirmed, but slew-rate limited from 0.0 -> 0.4 m/s
    cmd2 = planner.plan(obs, SafetyState.NOMINAL, requested_action="MOVE", parameters={"linear_velocity_m_s": 1.2})
    assert cmd2.authority_granted is True
    assert cmd2.parameters["linear_velocity_m_s"] == pytest.approx(0.4, abs=1e-6)

    # Frame 3: ramps from 0.4 -> 0.8 m/s
    cmd3 = planner.plan(obs, SafetyState.NOMINAL, requested_action="MOVE", parameters={"linear_velocity_m_s": 1.2})
    assert cmd3.authority_granted is True
    assert cmd3.parameters["linear_velocity_m_s"] == pytest.approx(0.8, abs=1e-6)


def test_hil_closed_loop_fault_injection_zero_unsafe_actuations() -> None:
    """Roadmap 20.7: Verify HIL closed-loop simulation under intermittent sensor/model dropout has 0 unsafe actuations."""
    res = HILClosedLoopSimulator.run_scenario(
        scenario_name="INTERMITTENT_SENSOR_DROPOUT",
        ticks=200,
        seed=42,
    )
    assert res.passed is True
    assert res.degraded_ticks > 0
    assert res.safe_stop_ticks > 0
    assert res.unsafe_actuation_violations == 0
    assert res.final_position_error_m < 0.25


def test_long_run_environmental_domain_robustness_scenarios() -> None:
    """Roadmap 20.9: Verify all 5 environmental domain stress scenarios pass with zero unsafe actuations."""
    suite = HILClosedLoopSimulator.run_full_hil_suite(ticks_per_scenario=150)
    assert suite.all_scenarios_passed is True
    assert suite.zero_unsafe_actuations_verified is True
    assert suite.unsafe_actuation_violations == 0
    assert len(suite.environmental_scenarios) == 5

    by_name = {s.scenario_name: s for s in suite.environmental_scenarios}
    for name in HILClosedLoopSimulator.SCENARIOS:
        assert by_name[name].passed is True
        assert by_name[name].unsafe_actuation_violations == 0
        assert by_name[name].hold_command_count > 0


def test_application_specific_pre_deployment_safety_review() -> None:
    """Roadmap 20.10: Verify pre-deployment application safety review evaluates all 8 safety/timing criteria."""
    signoff = ApplicationDeploymentReviewer.review_application(
        application_id="space_rover_docking_v1",
        platform_profile="radiation_hardened_arm64",
    )
    assert signoff.deployment_approved is True
    assert signoff.calibration_verified is True
    assert signoff.synchronization_contract_met is True
    assert signoff.coordinate_frames_invertible is True
    assert signoff.wcet_within_deadline is True
    assert signoff.fault_injection_safe_stop_verified is True
    assert signoff.zero_raw_score_actuations is True
    assert signoff.environmental_robustness_passed is True
    assert signoff.human_safety_officer_signoff_required is True
    assert len(signoff.evidence_sha256) == 64


def test_vision_engine_robotics_facade_and_locked_artifacts(tmp_path: Path) -> None:
    """Verify VisionEngine robotics facade methods and generation of the 3 locked FAZ 20 JSON artifacts."""
    assert hasattr(stv, "robotics")
    engine = VisionEngine()

    hil_dict = engine.run_robotics_hil_simulation(ticks_per_scenario=80)
    assert hil_dict["zero_unsafe_actuations_verified"] is True
    assert hil_dict["all_scenarios_passed"] is True

    wcet_dict = engine.audit_robotics_safety_and_wcet()
    assert wcet_dict["calibration_health"]["is_valid"] is True
    assert wcet_dict["latency_stats"]["missed_deadlines"] == 0

    rev_dict = engine.verify_robotics_deployment_readiness("autonomous_ugv_nav_v1")
    assert rev_dict["deployment_approved"] is True

    bench = run_robotics_benchmarks(output_dir=tmp_path)
    p1 = Path(bench["robotics_hil_simulation_report_path"])
    p2 = Path(bench["robotics_wcet_and_sync_audit_path"])
    p3 = Path(bench["robotics_deployment_safety_signoff_path"])
    assert p1.is_file()
    assert p2.is_file()
    assert p3.is_file()

    d1 = json.loads(p1.read_text(encoding="utf-8"))
    d2 = json.loads(p2.read_text(encoding="utf-8"))
    d3 = json.loads(p3.read_text(encoding="utf-8"))
    assert d1["phase"] == "FAZ_20_ROBOTICS_INTEGRATION"
    assert d2["calibration_health"]["is_valid"] is True
    assert d3["safety_signoff"]["deployment_approved"] is True
