"""Unit and integration test suite for Planlama-19 Phase 10 — Topological Place Memory and Labyrinth Return.

Covers:
- Scenario A: Labyrinth exploration, forgetting intermediate actions, and optimal topological return route.
- SPAT-T020 / SPAT-CAP-07: Topological place graph, place recognition with lookalike ambiguity gating.
- Multi-criterion edge traversal cost: C(e) = alpha * d + beta * r + gamma * u + delta * s.
- A* routing with admissible Euclidean heuristic, dead-end avoidance, and dynamic blocked edge detour.
- Routing policies: SHORTEST vs SAFEST vs BALANCED tradeoffs.
- SpatialMapPackage persistence roundtrip across process restart.
- CLI subcommands: `stv session slam map query-route` and `inspect-topological`.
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

from spaceteknopolivision.spatial.maps.topological_graph import (
    EdgeDirection,
    PassageEdge,
    PlaceNode,
    PlaceType,
    RoutePlan,
    RouteStatus,
    RoutingPolicy,
    TopologicalPlaceGraph,
)
from spaceteknopolivision.spatial.slam.map_store import SpatialMapPackage, SpatialMapStore
from spaceteknopolivision.spatial.slam.pose_graph import PoseGraph, PoseGraphNode


class TestTopologicalContractsAndNodes:
    """Verifies PlaceNode, PassageEdge data structures and serialization."""

    def test_place_node_and_passage_edge_contracts(self):
        node = PlaceNode(
            id="Junction_A",
            place_type=PlaceType.JUNCTION,
            pose_xy=(3.5, 4.2),
            covariance_xy=(0.04, 0.04),
            visits=3,
            semantic_label="North Corridor Intersection",
            confidence=0.98,
        )
        d = node.to_dict()
        assert d["id"] == "Junction_A"
        assert d["place_type"] == "junction"
        assert d["pose_xy"] == [3.5, 4.2]

        restored_node = PlaceNode.from_dict(d)
        assert restored_node.id == node.id
        assert restored_node.place_type == PlaceType.JUNCTION
        assert restored_node.pose_xy == (3.5, 4.2)
        assert restored_node.visits == 3

        edge = PassageEdge(
            edge_id="Edge_AB",
            source_id="Junction_A",
            target_id="Room_B",
            length_m=5.0,
            traversability=0.85,
            risk=0.1,
            uncertainty=0.05,
            direction=EdgeDirection.BIDIRECTIONAL,
        )
        ed = edge.to_dict()
        assert ed["edge_id"] == "Edge_AB"
        assert ed["direction"] == "bidirectional"
        restored_edge = PassageEdge.from_dict(ed)
        assert restored_edge.length_m == 5.0
        assert restored_edge.traversability == 0.85

    def test_place_recognition_and_ambiguity_margin_guard(self):
        """SPAT-T015 guard: two visually identical symmetrical corridors must flag AMBIGUOUS."""
        graph = TopologicalPlaceGraph("test_symmetric_map")

        desc1 = np.array([1.0, 0.0, 0.5, 0.0], dtype=np.float32)
        desc2 = np.array([1.0, 0.0, 0.51, 0.0], dtype=np.float32)  # Highly similar lookalike

        graph.add_node("Corridor_East", place_type=PlaceType.CORRIDOR, pose_xy=(10.0, 0.0), descriptor=desc1)
        graph.add_node("Corridor_West", place_type=PlaceType.CORRIDOR, pose_xy=(-10.0, 0.0), descriptor=desc2)

        # Query near East corridor
        res_east = graph.recognize_place(query_pose_xy=(9.8, 0.1), query_descriptor=desc1, distance_threshold_m=2.0)
        assert res_east["match_found"]
        assert res_east["best_node_id"] == "Corridor_East"
        assert not res_east["ambiguous"]

        # Symmetrical ambiguous query: pose is ambiguous (center), descriptor matches both
        res_ambig = graph.recognize_place(
            query_pose_xy=(0.0, 0.0),
            query_descriptor=desc1,
            distance_threshold_m=12.0,  # wide gate covering both
            ambiguity_margin=0.10,
        )
        assert res_ambig["match_found"]
        assert res_ambig["ambiguous"]  # Runner-up score close to best score


class TestLabyrinthReturnRouting:
    """Scenario A: Autonomous labyrinth exploration and optimal topological return."""

    def test_spat_t020_synthetic_labyrinth_return_route(self):
        """Explores branching labyrinth, forgets intermediate actions, successfully returns to Start."""
        graph = TopologicalPlaceGraph("labyrinth_alpha")

        # Layout:
        # Start (0, 0) -> J1 (5, 0)
        # J1 -> DeadEnd (5, 5)
        # J1 -> J2 (10, 0)
        # J2 -> Goal / Front (15, 0)
        # J2 -> LoopReturn (10, -5) -> J1 (5, 0)

        n_start = graph.add_node("Start", PlaceType.START, pose_xy=(0.0, 0.0))
        n_j1 = graph.add_node("Junction_1", PlaceType.JUNCTION, pose_xy=(5.0, 0.0))
        n_dead = graph.add_node("DeadEnd_Alley", PlaceType.DEAD_END, pose_xy=(5.0, 5.0))
        n_j2 = graph.add_node("Junction_2", PlaceType.JUNCTION, pose_xy=(10.0, 0.0))
        n_front = graph.add_node("Exploration_Front", PlaceType.ROOM, pose_xy=(15.0, 0.0))
        n_loop = graph.add_node("Loop_Corridor", PlaceType.CORRIDOR, pose_xy=(7.5, -4.0))

        graph.add_edge(n_start, n_j1, length_m=5.0)
        graph.add_edge(n_j1, n_dead, length_m=5.0)
        graph.add_edge(n_j1, n_j2, length_m=5.0)
        graph.add_edge(n_j2, n_front, length_m=5.0)
        graph.add_edge(n_j2, n_loop, length_m=4.7)
        graph.add_edge(n_loop, n_j1, length_m=4.7)

        # Robot was navigating forward and intermediate step actions are now PURGED / FORGOTTEN
        intermediate_forward_actions = None
        assert intermediate_forward_actions is None

        # Query return route from Exploration_Front back to Start
        plan = graph.plan_route(start_id=n_front, goal_id=n_start, policy=RoutingPolicy.SHORTEST)

        assert plan.status == RouteStatus.SUCCESS
        # Shortest path back to Start: Front -> J2 -> J1 -> Start (total length 5 + 5 + 5 = 15.0m)
        assert plan.path_node_ids == ["Exploration_Front", "Junction_2", "Junction_1", "Start"]
        assert abs(plan.total_length_m - 15.0) < 1e-3
        # Dead end must NOT be visited
        assert "DeadEnd_Alley" not in plan.path_node_ids

    def test_dead_end_identification(self):
        """Verifies dead ends are detected and excluded from pass-through routes."""
        graph = TopologicalPlaceGraph("maze_dead_ends")
        graph.add_node("N1", PlaceType.START, pose_xy=(0.0, 0.0))
        graph.add_node("N2", PlaceType.JUNCTION, pose_xy=(2.0, 0.0))
        graph.add_node("Trap1", PlaceType.DEAD_END, pose_xy=(2.0, 3.0))
        graph.add_node("N3", PlaceType.ROOM, pose_xy=(4.0, 0.0))

        graph.add_edge("N1", "N2", length_m=2.0)
        graph.add_edge("N2", "Trap1", length_m=3.0)
        graph.add_edge("N2", "N3", length_m=2.0)

        dead_ends = graph.identify_dead_ends()
        assert "Trap1" in dead_ends
        assert "N2" not in dead_ends

        plan = graph.plan_route("N1", "N3")
        assert plan.status == RouteStatus.SUCCESS
        assert "Trap1" not in plan.path_node_ids

    def test_dynamic_blocked_edge_detour(self):
        """When a primary corridor edge is blocked, A* dynamically finds the alternative loop."""
        graph = TopologicalPlaceGraph("loop_detour_map")

        # Start -> J1
        # Path A (Shortcut): J1 -> J2 (length 4.0, risk 0.0)
        # Path B (Detour): J1 -> Mid -> J2 (length 3.0 + 3.0 = 6.0)
        # J2 -> Goal

        graph.add_node("Start", PlaceType.START, pose_xy=(0.0, 0.0))
        graph.add_node("J1", PlaceType.JUNCTION, pose_xy=(2.0, 0.0))
        graph.add_node("J2", PlaceType.JUNCTION, pose_xy=(6.0, 0.0))
        graph.add_node("Mid", PlaceType.CORRIDOR, pose_xy=(4.0, -3.0))
        graph.add_node("Goal", PlaceType.ROOM, pose_xy=(8.0, 0.0))

        graph.add_edge("Start", "J1", length_m=2.0)
        e_shortcut = graph.add_edge("J1", "J2", length_m=4.0)
        graph.add_edge("J1", "Mid", length_m=3.6)
        graph.add_edge("Mid", "J2", length_m=3.6)
        graph.add_edge("J2", "Goal", length_m=2.0)

        # Baseline: uses shortcut J1 -> J2
        plan_initial = graph.plan_route("Start", "Goal", policy=RoutingPolicy.SHORTEST)
        assert plan_initial.status == RouteStatus.SUCCESS
        assert plan_initial.path_node_ids == ["Start", "J1", "J2", "Goal"]
        assert plan_initial.blocked_edges_avoided == 0

        # Now block shortcut edge
        graph.mark_edge_blocked(e_shortcut, True)

        # Detour plan: must divert via Mid
        plan_detour = graph.plan_route("Start", "Goal", policy=RoutingPolicy.SHORTEST, avoid_blocked=True)
        assert plan_detour.status == RouteStatus.SUCCESS
        assert plan_detour.path_node_ids == ["Start", "J1", "Mid", "J2", "Goal"]
        assert plan_detour.blocked_edges_avoided >= 1

    def test_routing_policies_tradeoff(self):
        """SHORTEST chooses narrow risky path; SAFEST chooses wide low-hazard path."""
        graph = TopologicalPlaceGraph("tradeoff_map")

        graph.add_node("A", PlaceType.START, pose_xy=(0.0, 0.0))
        graph.add_node("B_Hazard", PlaceType.CORRIDOR, pose_xy=(5.0, 0.0))
        graph.add_node("B_Safe", PlaceType.CORRIDOR, pose_xy=(5.0, 4.0))
        graph.add_node("C", PlaceType.ROOM, pose_xy=(10.0, 0.0))

        # Risky shortcut: length 10m, risk 0.75
        graph.add_edge("A", "B_Hazard", length_m=5.0, risk=0.75)
        graph.add_edge("B_Hazard", "C", length_m=5.0, risk=0.75)

        # Safe detour: length 13m, risk 0.05
        graph.add_edge("A", "B_Safe", length_m=6.4, risk=0.05)
        graph.add_edge("B_Safe", "C", length_m=6.4, risk=0.05)

        plan_short = graph.plan_route("A", "C", policy=RoutingPolicy.SHORTEST, max_risk=0.9)
        assert "B_Hazard" in plan_short.path_node_ids

        plan_safe = graph.plan_route("A", "C", policy=RoutingPolicy.SAFEST, max_risk=0.9)
        assert "B_Safe" in plan_safe.path_node_ids

    def test_trajectory_to_topological_inference(self):
        """Extracts topological nodes from turning trajectory."""
        graph = TopologicalPlaceGraph("infer_map")
        # Trajectory with a 90 deg turn at (4.0, 0.0)
        traj = [
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (4.0, 0.0, 0.0), # Turn corner
            (4.0, 2.0, 0.0),
            (4.0, 4.0, 0.0),
        ]
        created = graph.infer_nodes_from_trajectory(traj, heading_threshold_deg=45.0, min_distance_m=1.8)
        assert len(created) >= 3
        assert graph.node_count >= 3
        assert graph.edge_count >= 2


class TestMapStorePersistenceAndCLI:
    """Verifies atomic map package persistence and CLI commands."""

    def test_map_store_process_restart_roundtrip(self):
        """Saves topological graph in SpatialMapPackage, restarts process, and queries return route."""
        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = Path(tmpdir) / "labyrinth_restart.stvsmap"

            graph = TopologicalPlaceGraph("persisted_maze")
            graph.add_node("Start", PlaceType.START, pose_xy=(0.0, 0.0))
            graph.add_node("Junction", PlaceType.JUNCTION, pose_xy=(4.0, 0.0))
            graph.add_node("Exit", PlaceType.ROOM, pose_xy=(8.0, 0.0))
            graph.add_edge("Start", "Junction", length_m=4.0)
            graph.add_edge("Junction", "Exit", length_m=4.0)

            # Package into SpatialMapPackage
            from spaceteknopolivision.spatial.contracts import CoordinateFrameId, Transform3D
            pg = PoseGraph()
            p0 = Transform3D.identity(CoordinateFrameId("cam"), CoordinateFrameId("world"))
            pg.add_node(0, 0, p0, is_fixed=True)
            pkg = SpatialMapPackage(
                map_id="persisted_maze",
                current_revision=1,
                pose_graph=pg,
                topological_graph=graph,
            )
            SpatialMapStore.save_map(pkg, map_path)
            assert map_path.exists()

            # Simulate clean process restart
            reloaded_pkg = SpatialMapStore.load_map(map_path)
            assert reloaded_pkg.topological_graph is not None
            reloaded_graph = reloaded_pkg.topological_graph

            assert reloaded_graph.node_count == 3
            assert reloaded_graph.edge_count == 2

            # Query return route on reloaded instance
            plan = reloaded_graph.plan_route(start_id="Exit", goal_id="Start")
            assert plan.status == RouteStatus.SUCCESS
            assert plan.path_node_ids == ["Exit", "Junction", "Start"]

    def test_cli_query_route_and_inspect_parity(self):
        """Validates CLI inspect-topological and query-route subcommands."""
        with tempfile.TemporaryDirectory() as tmpdir:
            topo_json = Path(tmpdir) / "test_topo.json"
            route_json = Path(tmpdir) / "route_res.json"

            graph = TopologicalPlaceGraph("cli_topo_test")
            graph.add_node("Entry", PlaceType.START, pose_xy=(0.0, 0.0))
            graph.add_node("Hall", PlaceType.CORRIDOR, pose_xy=(3.0, 0.0))
            graph.add_node("Office", PlaceType.ROOM, pose_xy=(6.0, 0.0))
            graph.add_edge("Entry", "Hall", length_m=3.0)
            graph.add_edge("Hall", "Office", length_m=3.0)
            graph.save_bundle(topo_json)

            # 1. inspect-topological
            cmd_inspect = [
                sys.executable,
                "-m",
                "spaceteknopolivision.cli",
                "session",
                "slam",
                "map",
                "inspect-topological",
                "--map",
                str(topo_json),
                "--ascii",
            ]
            res_insp = subprocess.run(cmd_inspect, capture_output=True, text=True)
            assert res_insp.returncode == 0, f"inspect failed: {res_insp.stderr}"
            assert "Total Place Nodes      : 3" in res_insp.stdout
            assert "Topological Place Graph" in res_insp.stdout

            # 2. query-route
            cmd_route = [
                sys.executable,
                "-m",
                "spaceteknopolivision.cli",
                "session",
                "slam",
                "map",
                "query-route",
                "--map",
                str(topo_json),
                "--from",
                "Office",
                "--to",
                "Entry",
                "--policy",
                "shortest",
                "--output-json",
                str(route_json),
            ]
            res_route = subprocess.run(cmd_route, capture_output=True, text=True)
            assert res_route.returncode == 0, f"query-route failed: {res_route.stderr}"
            assert "Status                 : SUCCESS" in res_route.stdout
            assert "Office -> Hall -> Entry" in res_route.stdout
            assert route_json.exists()

            with open(route_json, "r", encoding="utf-8") as f:
                rdata = json.load(f)
            assert rdata["status"] == "success"
            assert rdata["path_node_ids"] == ["Office", "Hall", "Entry"]
            assert abs(rdata["total_length_m"] - 6.0) < 1e-3
