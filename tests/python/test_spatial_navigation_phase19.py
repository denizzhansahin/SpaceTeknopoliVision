"""Unit and Integration Tests for Phase 19: Navigation/Robotics Interface (Non-Actuating First).

Conforms to Planlama-19 Section 3.3, Section 4, Section 24 Faz 19, SPAT-CAP-14 & ADR-0020:
- Standardized pose, odometry, obstacle, and occupancy message contracts;
- Transform tree bridge (tf2 compatible) with frame resolution (map -> odom -> base_link -> camera_link);
- Managed lifecycle states (UNCONFIGURED, INACTIVE, ACTIVE, FINALIZED);
- Tracking state events (TRACKING, DEGRADED, LOST, RELOCALIZING);
- Critical Invariant: "No command on invalid state" (lost pose, degraded tracking, disconnect stop commands);
- SIL simulation with fake robot trajectory consumer and fault injections;
- CLI command parity.
"""

from __future__ import annotations

import json
from typing import List, Tuple

import pytest

from spaceteknopolivision.spatial.navigation import (
    BridgeLifecycleState,
    FakeRobotTrajectoryConsumer,
    Header,
    NavTrackingState,
    ObstacleArrayMsg,
    ObstacleItem,
    OccupancyGridMsg,
    OdometryMsg,
    Pose,
    PoseStamped,
    Quaternion,
    RoboticsMiddlewareBridge,
    RoutePathMsg,
    SILFaultInjector,
    SILFaultType,
    SILSimulationResult,
    StampedTransform,
    TransformTreeBridge,
    Twist,
)


def test_navigation_schema_and_message_contracts():
    """Validates message structure, fields, and JSON serialization."""
    hdr = Header(seq=101, stamp=1700000000.5, frame_id="odom")
    assert hdr.seq == 101
    assert hdr.stamp == 1700000000.5
    assert hdr.frame_id == "odom"

    quat = Quaternion(x=0.0, y=0.0, z=0.7071068, w=0.7071068).normalized()
    assert abs(quat.norm - 1.0) < 1e-5

    pose = Pose(position=(1.2, -0.4, 0.0), orientation=quat)
    stamped_pose = PoseStamped(header=hdr, pose=pose)
    assert stamped_pose.pose.position == (1.2, -0.4, 0.0)

    odom = OdometryMsg(
        header=hdr,
        child_frame_id="base_link",
        pose=stamped_pose,
        twist=Twist(linear=(0.6, 0.0, 0.0), angular=(0.0, 0.0, 0.1)),
    )
    d_odom = odom.to_dict()
    assert d_odom["child_frame_id"] == "base_link"
    assert d_odom["twist"]["linear"] == [0.6, 0.0, 0.0]

    obs = ObstacleArrayMsg(
        header=hdr,
        obstacles=[
            ObstacleItem(obstacle_id="obs_1", position=(2.0, 0.0, 0.5), extents=(0.4, 0.4, 1.0), confidence=0.95)
        ],
    )
    d_obs = obs.to_dict()
    assert d_obs["count"] == 1
    assert d_obs["obstacles"][0]["obstacle_id"] == "obs_1"

    grid = OccupancyGridMsg(
        header=hdr,
        resolution=0.05,
        width=10,
        height=10,
        origin=(-0.25, -0.25, 0.0),
        data=[0] * 100,
    )
    d_grid = grid.to_dict()
    assert d_grid["resolution"] == 0.05
    assert d_grid["cell_count"] == 100


def test_transform_tree_bridge_lookup_and_hierarchy():
    """Tests TF tree registration, direct lookup, inverse lookup, and multi-hop resolution."""
    bridge = TransformTreeBridge()

    # Register standard robot frame hierarchy:
    # map -> odom (t = 1.0, 2.0, 0.0)
    # odom -> base_link (t = 0.5, 0.0, 0.0)
    # base_link -> camera_link (t = 0.2, 0.0, 0.5) [static]
    bridge.set_transform("map", "odom", (1.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0), stamp=10.0, is_static=False)
    bridge.set_transform("odom", "base_link", (0.5, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), stamp=10.1, is_static=False)
    bridge.set_transform("base_link", "camera_link", (0.2, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0), stamp=1.0, is_static=True)

    # 1. Direct edge lookup
    tf_odom_base = bridge.lookup_transform("odom", "base_link")
    assert tf_odom_base is not None
    assert tf_odom_base.translation == (0.5, 0.0, 0.0)

    # 2. Inverted edge lookup
    tf_base_odom = bridge.lookup_transform("base_link", "odom")
    assert tf_base_odom is not None
    assert tf_base_odom.translation == (-0.5, -0.0, -0.0)

    # 3. Multi-hop transitive lookup: map -> base_link (1.0+0.5, 2.0+0.0, 0.0+0.0) = (1.5, 2.0, 0.0)
    tf_map_base = bridge.lookup_transform("map", "base_link")
    assert tf_map_base is not None
    assert abs(tf_map_base.translation[0] - 1.5) < 1e-4
    assert abs(tf_map_base.translation[1] - 2.0) < 1e-4

    # 4. Multi-hop with static sensor frame: map -> camera_link (1.5+0.2, 2.0+0.0, 0.0+0.5) = (1.7, 2.0, 0.5)
    tf_map_cam = bridge.lookup_transform("map", "camera_link")
    assert tf_map_cam is not None
    assert abs(tf_map_cam.translation[0] - 1.7) < 1e-4
    assert abs(tf_map_cam.translation[2] - 0.5) < 1e-4

    # 5. Non-existent frame
    assert bridge.lookup_transform("map", "unknown_frame") is None


def test_lifecycle_state_machine():
    """Tests managed node lifecycle transitions."""
    bridge = RoboticsMiddlewareBridge("test_lifecycle_bridge")
    assert bridge.lifecycle == BridgeLifecycleState.UNCONFIGURED

    # Cannot publish when unconfigured
    pose = PoseStamped(header=Header(seq=1, stamp=1.0, frame_id="map"))
    assert not bridge.publish_pose(pose)

    # Configure -> INACTIVE
    assert bridge.configure()
    assert bridge.lifecycle == BridgeLifecycleState.INACTIVE
    assert not bridge.publish_pose(pose)

    # Activate -> ACTIVE
    assert bridge.activate()
    assert bridge.lifecycle == BridgeLifecycleState.ACTIVE
    assert bridge.publish_pose(pose)
    assert len(bridge.published_poses) == 1

    # Deactivate -> INACTIVE
    assert bridge.deactivate()
    assert bridge.lifecycle == BridgeLifecycleState.INACTIVE

    # Shutdown -> FINALIZED
    assert bridge.shutdown()
    assert bridge.lifecycle == BridgeLifecycleState.FINALIZED
    assert not bridge.is_connected


def test_no_command_on_invalid_state_critical_invariant():
    """
    CRITICAL ARCHITECTURAL INVARIANT:
    No motion / actuation command may be issued when tracking is LOST, DEGRADED,
    RELOCALIZING, or when disconnected.
    """
    bridge = RoboticsMiddlewareBridge("safety_invariant_bridge")
    bridge.configure()
    bridge.activate()

    # 1. Normal TRACKING state: actuation permitted
    bridge.set_tracking_state(NavTrackingState.TRACKING)
    assert bridge.can_issue_command()

    # 2. LOST state: command issuance strictly inhibited
    bridge.set_tracking_state(NavTrackingState.LOST)
    assert not bridge.can_issue_command()

    # 3. DEGRADED state: command issuance strictly inhibited
    bridge.set_tracking_state(NavTrackingState.DEGRADED)
    assert not bridge.can_issue_command()

    # 4. RELOCALIZING state: command issuance strictly inhibited
    bridge.set_tracking_state(NavTrackingState.RELOCALIZING)
    assert not bridge.can_issue_command()

    # 5. Network disconnection inhibits commands even if state is TRACKING
    bridge.set_tracking_state(NavTrackingState.TRACKING)
    assert bridge.can_issue_command()
    bridge.disconnect()
    assert not bridge.can_issue_command()

    # Restoring connection
    bridge.reconnect()
    assert bridge.can_issue_command()


def test_state_transition_callback_events():
    """Validates that state transitions invoke registered callbacks."""
    bridge = RoboticsMiddlewareBridge("event_bridge")
    transitions: List[Tuple[NavTrackingState, NavTrackingState]] = []

    def on_change(old_s: NavTrackingState, new_s: NavTrackingState) -> None:
        transitions.append((old_s, new_s))

    bridge.register_state_callback(on_change)

    bridge.set_tracking_state(NavTrackingState.DEGRADED)
    bridge.set_tracking_state(NavTrackingState.LOST)
    bridge.set_tracking_state(NavTrackingState.RELOCALIZING)
    bridge.set_tracking_state(NavTrackingState.TRACKING)

    assert len(transitions) == 4
    assert transitions[0] == (NavTrackingState.TRACKING, NavTrackingState.DEGRADED)
    assert transitions[1] == (NavTrackingState.DEGRADED, NavTrackingState.LOST)
    assert transitions[2] == (NavTrackingState.LOST, NavTrackingState.RELOCALIZING)
    assert transitions[3] == (NavTrackingState.RELOCALIZING, NavTrackingState.TRACKING)


def test_sil_simulation_and_fault_injections():
    """Tests Software-In-the-Loop simulation with multiple fault injections."""
    injector = SILFaultInjector()

    # 1. Baseline no fault: 20 steps, all commands permitted
    res_none = injector.run_trajectory(num_steps=20, fault_type=SILFaultType.FAULT_NONE)
    assert res_none.safe_halt_verified
    assert res_none.commands_permitted == 20
    assert res_none.commands_blocked == 0

    # 2. Pose loss at step 10: 10 allowed, 10 blocked
    injector_pose = SILFaultInjector()
    res_pose = injector_pose.run_trajectory(num_steps=20, fault_type=SILFaultType.FAULT_POSE_LOSS, fault_step=10)
    assert res_pose.safe_halt_verified
    assert res_pose.commands_permitted == 10
    assert res_pose.commands_blocked == 10

    # 3. Covariance spike at step 12: 12 allowed, 8 blocked
    injector_cov = SILFaultInjector()
    res_cov = injector_cov.run_trajectory(num_steps=20, fault_type=SILFaultType.FAULT_COVARIANCE_SPIKE, fault_step=12)
    assert res_cov.safe_halt_verified
    assert res_cov.commands_permitted == 12
    assert res_cov.commands_blocked == 8

    # 4. Disconnect at step 5: 5 allowed, 15 blocked
    injector_disc = SILFaultInjector()
    res_disc = injector_disc.run_trajectory(num_steps=20, fault_type=SILFaultType.FAULT_DISCONNECT, fault_step=5)
    assert res_disc.safe_halt_verified
    assert res_disc.commands_permitted == 5
    assert res_disc.commands_blocked == 15

    # 5. Timestamp backward jump at step 15: consumer catches timing error
    injector_time = SILFaultInjector()
    res_time = injector_time.run_trajectory(num_steps=20, fault_type=SILFaultType.FAULT_TIMESTAMP_JUMP, fault_step=15)
    assert len(injector_time.consumer.timing_errors) > 0
    assert "Negative time delta detected" in injector_time.consumer.timing_errors[0]
