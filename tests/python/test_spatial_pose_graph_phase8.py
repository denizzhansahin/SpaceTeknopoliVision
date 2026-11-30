"""Unit and integration test suite for Planlama-19 Phase 8 — Pose Graph, Loop Closure & Map Persistence.

Covers:
- SPAT-T014: True loop closure in closed-loop trajectory reduces chi2 residual and ATE drift.
- SPAT-T015: Repeated lookalike corridor rejection (runner-up margin gate flags AMBIGUOUS_HOLD).
- SPAT-T016: Lossless map package commit, atomic disk write, and process restart roundtrip.
- Entity anchor updating: Delta SE(3) transforms update EntityStore world poses and bump revision.
- Outlier loop rejection: Huber robust loss and chi2 gating deactivate corrupted edges.
- CLI session slam subcommands: loop-closure, optimize, map inspect/export/import.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.geometry3d.pose3d import Pose3D
from spaceteknopolivision.spatial.contracts import (
    CoordinateFrameId,
    Covariance6D,
    EntityId,
    EntityRecord,
    FrameKey,
    IdentityStatus,
    MapId,
    MapRevision,
    MapRevisionId,
    PoseEstimate,
    ScaleStatus,
    TrackingStatus,
    Transform3D,
)
from spaceteknopolivision.spatial.entities.store import EntityStore
from spaceteknopolivision.spatial.slam.loop_detector import (
    KeyframeDescriptor,
    LoopCandidate,
    LoopDetector,
    LoopDetectorConfig,
)
from spaceteknopolivision.spatial.slam.map_store import (
    SpatialMapPackage,
    SpatialMapStore,
)
from spaceteknopolivision.spatial.slam.metrics import compute_ate
from spaceteknopolivision.spatial.slam.pose_graph import (
    OptimizationReport,
    PoseGraph,
    PoseGraphEdge,
    PoseGraphNode,
    PoseGraphOptimizer,
    PoseGraphOptimizerConfig,
    huber_loss_weight,
)
from spaceteknopolivision.spatial.slam.trajectory import CameraTrajectory


def _build_square_loop_poses(
    side_length: int = 5,
    step_m: float = 1.0,
    drift_per_step: float = 0.05,
) -> Tuple[List[Transform3D], List[Transform3D]]:
    """Generates ground truth and drifted odometry poses in a square loop."""
    gt_positions = []
    # 4 sides: East, North, West, South
    x, y, z = 0.0, 0.0, 0.0
    dirs = [(step_m, 0.0), (0.0, step_m), (-step_m, 0.0), (0.0, -step_m)]
    
    gt_positions.append(np.array([x, y, z]))
    for dx, dy in dirs:
        for _ in range(side_length):
            x += dx
            y += dy
            gt_positions.append(np.array([x, y, z]))

    gt_poses = []
    drifted_poses = []
    accum_drift = np.zeros(3)

    for i, pos in enumerate(gt_positions):
        gt_tf = Transform3D.from_quaternion(
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            translation_xyz=pos,
            from_frame=CoordinateFrameId("camera"),
            to_frame=CoordinateFrameId("world"),
            timestamp_ns=i * 100_000_000,
        )
        gt_poses.append(gt_tf)

        if i > 0:
            accum_drift += np.array([drift_per_step, drift_per_step * 0.5, 0.0])
        
        dr_tf = Transform3D.from_quaternion(
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            translation_xyz=pos + accum_drift,
            from_frame=CoordinateFrameId("camera"),
            to_frame=CoordinateFrameId("world"),
            timestamp_ns=i * 100_000_000,
        )
        drifted_poses.append(dr_tf)

    return gt_poses, drifted_poses


def _to_pose_estimate(tf: Transform3D, seq_id: int) -> PoseEstimate:
    return PoseEstimate(
        frame_key=FrameKey("session_test", "cam0", seq_id, tf.timestamp_ns),
        T_world_from_camera=tf,
        covariance=Covariance6D.isotropic(1e-4, 1e-4),
        tracking_status=TrackingStatus.TRACKING,
        scale_status=ScaleStatus.METRIC_CONFIRMED,
    )


class TestPoseGraphOptimizationPhase8:
    """Tests core SE(3) pose graph formulation, Huber weighting, and LM optimization."""

    def test_huber_loss_weight(self) -> None:
        """Verifies Huber loss quadratic-to-linear transition at delta threshold."""
        assert huber_loss_weight(0.5, delta=1.0) == 1.0
        assert huber_loss_weight(1.0, delta=1.0) == 1.0
        assert pytest.approx(huber_loss_weight(2.0, delta=1.0), rel=1e-5) == 0.5
        assert pytest.approx(huber_loss_weight(4.0, delta=1.0), rel=1e-5) == 0.25

    def test_spat_t014_true_loop_closure_in_maze(self) -> None:
        """SPAT-T014: Verifies loop closure on drifted trajectory reduces chi2 residual and drift."""
        gt_poses, drifted_poses = _build_square_loop_poses(side_length=5, step_m=1.0, drift_per_step=0.04)
        N = len(drifted_poses)

        graph = PoseGraph()
        # Add nodes
        for i, pose in enumerate(drifted_poses):
            graph.add_node(
                node_id=i,
                keyframe_id=i,
                pose=pose,
                is_fixed=(i == 0),
                timestamp_ns=pose.timestamp_ns,
            )

        # Add sequential odometry edges
        info_odo = np.diag([100.0, 100.0, 100.0, 400.0, 400.0, 400.0])
        for i in range(N - 1):
            rel_meas = drifted_poses[i + 1].pose.compose(drifted_poses[i].pose.inverse())
            rel_tf = Transform3D(
                from_frame=CoordinateFrameId("node"),
                to_frame=CoordinateFrameId("node"),
                pose=rel_meas,
            )
            graph.add_edge(i, i + 1, rel_tf, info_odo, is_loop_closure=False)

        # Loop closure: connect last node back to first node with true relative measurement
        rel_loop_pose = gt_poses[0].pose.compose(gt_poses[-1].pose.inverse())
        rel_loop_tf = Transform3D(
            from_frame=CoordinateFrameId("node"),
            to_frame=CoordinateFrameId("node"),
            pose=rel_loop_pose,
        )
        info_loop = np.diag([200.0, 200.0, 200.0, 800.0, 800.0, 800.0])
        graph.add_edge(N - 1, 0, rel_loop_tf, info_loop, is_loop_closure=True)

        init_chi2 = graph.compute_total_chi2()
        assert init_chi2 > 1.0, "Expected significant initial residual before loop closure optimization"

        # Trajectory before optimization
        traj_before = CameraTrajectory()
        for i, node in graph.nodes.items():
            traj_before.add_pose(_to_pose_estimate(node.pose, i))

        gt_traj = CameraTrajectory()
        for i, p in enumerate(gt_poses):
            gt_traj.add_pose(_to_pose_estimate(p, i))

        ate_before = compute_ate(traj_before, gt_traj, align_se3=False)

        # Optimize
        optimizer = PoseGraphOptimizer(
            PoseGraphOptimizerConfig(
                max_iterations=50,
                huber_delta=1.5,
                max_chi2_gate=250.0,
                convergence_eps=1e-3,
            )
        )
        report = optimizer.optimize(graph)

        assert report.final_chi2 < init_chi2 * 0.35, "Final chi2 should be reduced by at least 65%"
        assert report.max_delta_norm > 0.05, "Expected non-trivial pose correction delta"

        # Trajectory after optimization
        traj_after = CameraTrajectory()
        for i, node in graph.nodes.items():
            traj_after.add_pose(_to_pose_estimate(node.pose, i))

        ate_after = compute_ate(traj_after, gt_traj, align_se3=False)
        assert ate_after.rmse < ate_before.rmse, f"ATE RMSE should improve: {ate_after.rmse:.4f} < {ate_before.rmse:.4f}"

    def test_spat_t015_repeated_lookalike_corridor_rejection(self) -> None:
        """SPAT-T015: Lookalike corridor runner-up margin gate marks AMBIGUOUS_HOLD / REJECTED_LOOKALIKE."""
        config = LoopDetectorConfig(
            similarity_threshold=0.80,
            lookalike_margin=0.05,
            min_temporal_gap=5,
            min_inliers=10,
        )
        detector = LoopDetector(config)

        # Base corridor descriptor
        base_desc = np.random.RandomState(42).randn(64).astype(np.float32)
        base_desc /= np.linalg.norm(base_desc)

        # Corridor 1 (node 5): nearly identical to base corridor
        desc_kf5 = base_desc + 0.01 * np.random.RandomState(1).randn(64).astype(np.float32)
        desc_kf5 /= np.linalg.norm(desc_kf5)
        detector.add_keyframe_descriptor(KeyframeDescriptor(5, desc_kf5, timestamp_ns=500_000_000))

        # Corridor 2 (node 15): repeated lookalike corridor!
        desc_kf15 = base_desc + 0.012 * np.random.RandomState(2).randn(64).astype(np.float32)
        desc_kf15 /= np.linalg.norm(desc_kf15)
        detector.add_keyframe_descriptor(KeyframeDescriptor(15, desc_kf15, timestamp_ns=1_500_000_000))

        # Query at node 25 (robot in lookalike corridor again)
        desc_kf25 = base_desc.copy()
        query = KeyframeDescriptor(25, desc_kf25, timestamp_ns=2_500_000_000)

        candidates = detector.detect_candidates(query, current_node=25)
        assert len(candidates) >= 1
        cand = candidates[0]

        # Margin between node 5 and node 15 is < 0.05 -> flagged ambiguous
        assert cand.is_ambiguous is True
        assert cand.status == "AMBIGUOUS_HOLD"
        assert cand.similarity_margin < 0.05

        # Geometric verification on ambiguous candidate MUST reject without corrupting map
        verified_cand = detector.verify_candidate_geometry(cand)
        assert verified_cand.is_verified is False
        assert verified_cand.status == "REJECTED_LOOKALIKE"

    def test_outlier_loop_closure_gating(self) -> None:
        """Verifies that an inconsistent outlier loop edge is deactivated by consistency gating."""
        graph = PoseGraph()
        p0 = Transform3D.identity(CoordinateFrameId("camera"), CoordinateFrameId("world"))
        p1 = Transform3D.from_quaternion([1, 0, 0, 0], [1, 0, 0], CoordinateFrameId("camera"), CoordinateFrameId("world"))
        p2 = Transform3D.from_quaternion([1, 0, 0, 0], [2, 0, 0], CoordinateFrameId("camera"), CoordinateFrameId("world"))

        graph.add_node(0, 0, p0, is_fixed=True)
        graph.add_node(1, 1, p1)
        graph.add_node(2, 2, p2)

        info = np.eye(6) * 100.0
        rel1 = Transform3D.from_quaternion([1, 0, 0, 0], [1, 0, 0], CoordinateFrameId("node"), CoordinateFrameId("node"))
        graph.add_edge(0, 1, rel1, info)
        graph.add_edge(1, 2, rel1, info)

        # Corrupted outlier loop edge claiming node 2 is 50 meters away from node 0
        corrupt_rel = Transform3D.from_quaternion([1, 0, 0, 0], [50, 0, 0], CoordinateFrameId("node"), CoordinateFrameId("node"))
        graph.add_edge(2, 0, corrupt_rel, info, is_loop_closure=True)

        report = graph.optimize(max_iterations=10, max_chi2_gate=25.0)
        assert report.rejected_loops >= 1, "Inconsistent loop edge should be rejected by pre-filter gate"
        assert graph.edges[-1].is_active is False


class TestSpatialMapStorePhase8:
    """Tests atomic persistence, map inspection, and entity anchor updating."""

    def test_spat_t016_map_commit_and_process_restart(self) -> None:
        """SPAT-T016: Complete map package atomic save and load roundtrip across simulated restart."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            target_path = Path(tmp_dir) / "maps" / "facility_level1.json"

            # Create sample map
            graph = PoseGraph()
            p0 = Transform3D.identity(CoordinateFrameId("cam"), CoordinateFrameId("world"))
            p1 = Transform3D.from_quaternion([1, 0, 0, 0], [1.5, 0.2, 0.0], CoordinateFrameId("cam"), CoordinateFrameId("world"))
            graph.add_node(0, 0, p0, is_fixed=True)
            graph.add_node(1, 1, p1)
            info = np.eye(6) * 50.0
            graph.add_edge(0, 1, p1, info)

            pts_3d = np.array([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]], dtype=np.float64)
            kf0 = KeyframeDescriptor(0, np.ones(32, dtype=np.float32), timestamp_ns=1_000, pose=p0, points_3d=pts_3d)
            kf1 = KeyframeDescriptor(1, np.zeros(32, dtype=np.float32), timestamp_ns=2_000, pose=p1)

            rev0 = MapRevision(
                revision_id=MapRevisionId(MapId("facility_level1"), 0),
                created_at_ns=1_000_000,
                reason="initial_build",
            )

            pkg = SpatialMapPackage(
                map_id="facility_level1",
                current_revision=0,
                pose_graph=graph,
                keyframes={0: kf0, 1: kf1},
                revisions=[rev0],
                entity_anchors={"entity-valve-01": 1},
                metadata={"site": "technopoli_hangar_b"},
            )

            # Atomic save
            SpatialMapStore.save_map(pkg, target_path)
            assert target_path.exists()

            # Inspect
            summary = SpatialMapStore.inspect_map(target_path)
            assert summary["map_id"] == "facility_level1"
            assert summary["node_count"] == 2
            assert summary["edge_count"] == 1
            assert summary["keyframe_count"] == 2
            assert summary["entity_anchor_count"] == 1

            # Simulate process restart by fresh load
            loaded_pkg = SpatialMapStore.load_map(target_path)
            assert loaded_pkg.map_id == "facility_level1"
            assert loaded_pkg.current_revision == 0
            assert len(loaded_pkg.pose_graph.nodes) == 2
            assert len(loaded_pkg.pose_graph.edges) == 1
            assert loaded_pkg.entity_anchors == {"entity-valve-01": 1}
            assert loaded_pkg.metadata["site"] == "technopoli_hangar_b"
            np.testing.assert_allclose(loaded_pkg.keyframes[0].points_3d, pts_3d)

    def test_entity_anchor_update_on_loop_closure(self) -> None:
        """Verifies that loop closure delta transforms update anchored EntityRecord poses in EntityStore."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "entities.db")
            store = EntityStore(db_path)

            try:
                # 1. Register an entity anchored at keyframe node 2
                obj_pose = Transform3D.from_quaternion(
                    quaternion_wxyz=[1, 0, 0, 0],
                    translation_xyz=[5.0, 0.0, 1.2],
                    from_frame=CoordinateFrameId("object"),
                    to_frame=CoordinateFrameId("world"),
                    map_revision=MapRevisionId(MapId("map_alpha"), 0),
                )
                record = EntityRecord(
                    entity_id=EntityId("entity-pump-42"),
                    canonical_label="hydraulic_pump",
                    user_aliases=("main_pump",),
                    identity_status=IdentityStatus.CONFIRMED,
                    created_at_ns=1_000_000,
                    first_seen_ns=1_000_000,
                    last_seen_ns=1_000_000,
                    last_known_pose_world_from_object=obj_pose,
                    map_revision=MapRevisionId(MapId("map_alpha"), 0),
                )
                store.register_entity(record)

                # 2. Setup map package with entity anchor
                graph = PoseGraph()
                graph.add_node(0, 0, Transform3D.identity(CoordinateFrameId("cam"), CoordinateFrameId("world")), is_fixed=True)
                p2 = Transform3D.from_quaternion([1, 0, 0, 0], [4.8, 0.1, 0.0], CoordinateFrameId("cam"), CoordinateFrameId("world"))
                graph.add_node(2, 2, p2)

                pkg = SpatialMapPackage(
                    map_id="map_alpha",
                    current_revision=0,
                    pose_graph=graph,
                    entity_anchors={"entity-pump-42": 2},
                )

                # 3. Apply loop closure delta correction (+0.2m in X, +0.1m in Y)
                delta_tf = Transform3D.from_quaternion(
                    quaternion_wxyz=[1, 0, 0, 0],
                    translation_xyz=[0.2, 0.1, 0.0],
                    from_frame=CoordinateFrameId("world"),
                    to_frame=CoordinateFrameId("world"),
                )
                delta_map = {2: delta_tf}

                new_rev = SpatialMapStore.apply_map_revision(pkg, delta_map, entity_store=store)

                assert pkg.current_revision == 1
                assert new_rev.revision_id.revision == 1

                # 4. Verify EntityStore updated pose
                updated_ent = store.get_entity(EntityId("entity-pump-42"))
                assert updated_ent is not None
                assert updated_ent.map_revision.revision == 1
                # Expected pose: [5.0 + 0.2, 0.0 + 0.1, 1.2] = [5.2, 0.1, 1.2]
                pos = updated_ent.last_known_pose_world_from_object.translation_m
                np.testing.assert_allclose(pos, [5.2, 0.1, 1.2], atol=1e-5)
            finally:
                store.close()


class TestCLIPoseGraphPhase8:
    """Verifies CLI stv session slam subcommands."""

    def test_cli_session_slam_loop_closure_and_map_parity(self) -> None:
        """Verifies CLI commands: map inspect, loop-closure, optimize, map export, map import."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            map_path = str(Path(tmp_dir) / "test_map.json")
            opt_map_path = str(Path(tmp_dir) / "optimized_map.json")
            exported_path = str(Path(tmp_dir) / "exported_map.json")

            # Setup a mini map package with a closed loop
            gt_poses, drifted_poses = _build_square_loop_poses(side_length=3, step_m=1.0, drift_per_step=0.05)
            N = len(drifted_poses)

            graph = PoseGraph()
            keyframes = {}
            for i, p in enumerate(drifted_poses):
                graph.add_node(i, i, p, is_fixed=(i == 0))
                # Distinct descriptors, but node 0 and node N-1 are similar (loop closure!)
                desc = np.random.RandomState(i).randn(32).astype(np.float32)
                desc /= np.linalg.norm(desc)
                if i == N - 1:
                    # Make last node close to node 0
                    desc = keyframes[0].descriptor.copy() + 0.01 * np.random.RandomState(99).randn(32).astype(np.float32)
                    desc /= np.linalg.norm(desc)
                keyframes[i] = KeyframeDescriptor(i, desc, timestamp_ns=i * 100_000_000, pose=p)

            info = np.eye(6) * 100.0
            for i in range(N - 1):
                rel = drifted_poses[i + 1].pose.compose(drifted_poses[i].pose.inverse())
                rel_tf = Transform3D(CoordinateFrameId("node"), CoordinateFrameId("node"), rel)
                graph.add_edge(i, i + 1, rel_tf, info)

            # Loop edge
            rel_loop = gt_poses[0].pose.compose(gt_poses[-1].pose.inverse())
            graph.add_edge(N - 1, 0, Transform3D(CoordinateFrameId("node"), CoordinateFrameId("node"), rel_loop), info, is_loop_closure=True)

            pkg = SpatialMapPackage(
                map_id="cli_test_loop",
                current_revision=0,
                pose_graph=graph,
                keyframes=keyframes,
            )
            SpatialMapStore.save_map(pkg, map_path)

            # 1. Test `stv session slam map inspect`
            res_insp = subprocess.run(
                [sys.executable, "spaceteknopolivision/cli.py", "session", "slam", "map", "inspect", "--map", map_path],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "Spatial Map Package: cli_test_loop" in res_insp.stdout
            assert "Nodes / Keyframes" in res_insp.stdout

            # 2. Test `stv session slam loop-closure`
            res_lc = subprocess.run(
                [sys.executable, "spaceteknopolivision/cli.py", "session", "slam", "loop-closure", "--map", map_path, "--threshold", "0.75"],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "SLAM Loop Closure Detection Report" in res_lc.stdout
            assert "Total Keyframes" in res_lc.stdout

            # 3. Test `stv session slam optimize`
            res_opt = subprocess.run(
                [sys.executable, "spaceteknopolivision/cli.py", "session", "slam", "optimize", "--map", map_path, "--output-map", opt_map_path],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "SE(3) Pose Graph Optimization Report" in res_opt.stdout
            assert "Converged" in res_opt.stdout
            assert Path(opt_map_path).exists()

            # 4. Test `stv session slam map export`
            res_exp = subprocess.run(
                [sys.executable, "spaceteknopolivision/cli.py", "session", "slam", "map", "export", "--map", opt_map_path, "--output", exported_path],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "Exported map 'cli_test_loop'" in res_exp.stdout
            assert Path(exported_path).exists()

            # 5. Test `stv session slam map import`
            res_imp = subprocess.run(
                [sys.executable, "spaceteknopolivision/cli.py", "session", "slam", "map", "import", "--map", exported_path],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "Imported and verified map 'cli_test_loop'" in res_imp.stdout
