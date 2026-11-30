import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from spaceteknopolivision.spatial.scene_graph import (
    BoundingBox3D,
    ConfirmedUserLabel,
    DirectionalFrame,
    EdgeType,
    NodeType,
    ReferenceFrameKind,
    RoomHypothesis,
    SemanticSceneGraph,
    SupportSurface,
    check_containment_in_polygon,
    check_proximity,
    check_support_relation,
    compute_frame_directional_relation,
    export_scene_graph_mermaid,
    render_scene_graph_ascii,
)
from spaceteknopolivision.spatial.slam.map_store import SpatialMapPackage, SpatialMapStore
from spaceteknopolivision.spatial.slam.pose_graph import PoseGraph, PoseGraphNode
from spaceteknopolivision.spatial.contracts import Transform3D


def test_frame_aware_directional_relation_and_180_inversion():
    # Object A (Phone) and Object B (Cup)
    bbox_a = BoundingBox3D(center=(-0.3, 2.0, 0.8), extents=(0.15, 0.08, 0.02))
    bbox_b = BoundingBox3D(center=(0.3, 2.0, 0.8), extents=(0.10, 0.10, 0.12))

    # Observer 1: Facing forward (+Y). Right is (+X).
    frame_north = DirectionalFrame(
        frame_type=ReferenceFrameKind.CAMERA,
        origin=(0.0, 0.0, 0.8),
        right=(1.0, 0.0, 0.0),
        forward=(0.0, 1.0, 0.0),
        up=(0.0, 0.0, 1.0),
    )
    lat_1, long_1, sx_1, sy_1 = compute_frame_directional_relation(bbox_a, bbox_b, frame_north)
    assert lat_1 == EdgeType.LEFT_OF
    assert sx_1 < -0.1

    # Observer 2: Rotated 180 degrees (Facing -Y). Right is (-X).
    frame_south = DirectionalFrame(
        frame_type=ReferenceFrameKind.CAMERA,
        origin=(0.0, 4.0, 0.8),
        right=(-1.0, 0.0, 0.0),
        forward=(0.0, -1.0, 0.0),
        up=(0.0, 0.0, 1.0),
    )
    lat_2, long_2, sx_2, sy_2 = compute_frame_directional_relation(bbox_a, bbox_b, frame_south)
    assert lat_2 == EdgeType.RIGHT_OF
    assert sx_2 > 0.1

    # Inversion invariance check
    assert math.isclose(sx_1, -sx_2, abs_tol=1e-6)


def test_planar_surface_support_and_floating_rejection():
    table = SupportSurface(
        center=(0.0, 1.5, 0.75),
        normal=(0.0, 0.0, 1.0),
        extent_x=1.2,
        extent_y=0.8,
    )

    # 1. Object resting properly on table
    mug_on_table = BoundingBox3D(center=(0.1, 1.5, 0.80), extents=(0.1, 0.1, 0.1))
    is_sup1, gap1, iou1 = check_support_relation(mug_on_table, table)
    assert is_sup1 is True
    assert math.isclose(gap1, 0.0, abs_tol=1e-5)

    # 2. Floating object in mid-air (gap = 25 cm > 5 cm threshold)
    floating_mug = BoundingBox3D(center=(0.1, 1.5, 1.05), extents=(0.1, 0.1, 0.1))
    is_sup2, gap2, iou2 = check_support_relation(floating_mug, table)
    assert is_sup2 is False
    assert gap2 > 0.20

    # 3. Object completely outside table horizontally
    mug_outside = BoundingBox3D(center=(2.0, 1.5, 0.80), extents=(0.1, 0.1, 0.1))
    is_sup3, gap3, iou3 = check_support_relation(mug_outside, table)
    assert is_sup3 is False

    # 4. Tilted surface (ramp > 15 degrees)
    tilted = SupportSurface(
        center=(0.0, 1.5, 0.75),
        normal=(0.573, 0.0, 0.819),  # ~35 deg tilt
        extent_x=1.2,
        extent_y=0.8,
    )
    is_sup4, gap4, iou4 = check_support_relation(mug_on_table, tilted)
    assert is_sup4 is False


def test_containment_in_room_and_proximity():
    room_poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 5.0), (0.0, 5.0)]

    assert check_containment_in_polygon(2.0, 2.5, room_poly) is True
    assert check_containment_in_polygon(6.0, 2.5, room_poly) is False

    box_a = BoundingBox3D(center=(0.0, 0.0, 0.0), extents=(0.2, 0.2, 0.2))
    box_b_near = BoundingBox3D(center=(0.4, 0.3, 0.0), extents=(0.2, 0.2, 0.2))
    box_c_far = BoundingBox3D(center=(2.0, 1.5, 0.0), extents=(0.2, 0.2, 0.2))

    is_near_b, dist_b = check_proximity(box_a, box_b_near, threshold=1.0)
    assert is_near_b is True
    assert math.isclose(dist_b, 0.5, abs_tol=1e-4)

    is_near_c, dist_c = check_proximity(box_a, box_c_far, threshold=1.0)
    assert is_near_c is False
    assert math.isclose(dist_c, 2.5, abs_tol=1e-4)


def test_room_hypothesis_vs_confirmed_label_separation():
    graph = SemanticSceneGraph(revision=1)

    hyp = RoomHypothesis(
        probabilities={"kitchen": 0.82, "dining_room": 0.18},
        top_category="kitchen",
        confidence=0.82,
    )
    room_node = graph.add_room(
        room_id="room_04",
        label="Room_04",
        hypotheses=hyp,
    )
    assert room_node.room_id == "room_04"
    assert room_node.room_hypotheses.top_category == "kitchen"
    assert room_node.confirmed_label is None

    # User confirms label
    success = graph.confirm_room_label("room_04", "Çalışma Odası", user="expert_tester")
    assert success is True

    updated_node = graph.get_node("room_04")
    assert updated_node.room_id == "room_04"
    assert updated_node.room_hypotheses.top_category == "kitchen"
    assert updated_node.confirmed_label.label == "Çalışma Odası"
    assert updated_node.confirmed_label.confirmed_by == "expert_tester"


def test_entity_relocation_and_temporal_movement_events():
    graph = SemanticSceneGraph(revision=1)

    graph.add_surface("surface_table1", "Dining Table", center=(0.0, 1.5, 0.75), extent_x=1.2, extent_y=0.8)
    graph.add_surface("surface_table2", "Office Desk", center=(3.0, 1.5, 0.75), extent_x=1.4, extent_y=0.7)

    mug_bbox1 = BoundingBox3D(center=(0.1, 1.5, 0.80), extents=(0.1, 0.1, 0.1))
    graph.add_entity("entity_mug_42", "Ceramic Mug", bbox=mug_bbox1, surface_id="surface_table1")

    # Verify initial support relation
    sup_entities = graph.find_supported_entities("surface_table1", active_only=True)
    assert len(sup_entities) == 1
    assert sup_entities[0].entity_id == "entity_mug_42"

    # Relocate Mug to Office Desk
    mug_bbox2 = BoundingBox3D(center=(3.1, 1.5, 0.80), extents=(0.1, 0.1, 0.1))
    event = graph.record_entity_movement("entity_mug_42", new_bbox=mug_bbox2, new_surface_id="surface_table2")
    assert event is not None
    assert event.entity_id == "entity_mug_42"
    assert event.from_surface_id == "surface_table1"
    assert event.to_surface_id == "surface_table2"

    # Verify old support edge is inactive
    old_edges = graph.find_edges(source_id="surface_table1", edge_types=[EdgeType.SUPPORTS], active_only=True)
    assert len(old_edges) == 0

    all_old_edges = graph.find_edges(source_id="surface_table1", edge_types=[EdgeType.SUPPORTS], active_only=False)
    assert len(all_old_edges) == 1
    assert all_old_edges[0].active is False
    assert all_old_edges[0].expired_at_utc is not None

    # Verify new support edge is active
    new_sup_entities = graph.find_supported_entities("surface_table2", active_only=True)
    assert len(new_sup_entities) == 1
    assert new_sup_entities[0].entity_id == "entity_mug_42"

    # Verify temporal movement event edges
    moved_from = graph.find_edges(source_id=event.event_id, edge_types=[EdgeType.MOVED_FROM])
    assert len(moved_from) == 1
    assert moved_from[0].target_id == "surface_table1"

    moved_to = graph.find_edges(source_id=event.event_id, edge_types=[EdgeType.MOVED_TO])
    assert len(moved_to) == 1
    assert moved_to[0].target_id == "surface_table2"


def test_scene_graph_atomic_persistence_and_map_package_roundtrip(tmp_path: Path):
    graph = SemanticSceneGraph(revision=2)
    graph.add_room("room_living", "Living Room", confirmed_label="Salon")
    graph.add_surface("surf_coffee_table", "Coffee Table", center=(1.0, 2.0, 0.45), extent_x=0.8, extent_y=0.5, room_id="room_living")
    phone_box = BoundingBox3D(center=(1.0, 2.0, 0.47), extents=(0.15, 0.08, 0.01))
    graph.add_entity("phone_99", "Smart Phone", bbox=phone_box, surface_id="surf_coffee_table", room_id="room_living")

    # Direct JSON save & load
    sg_json = tmp_path / "scene_graph.json"
    graph.save_json(sg_json)
    loaded_sg = SemanticSceneGraph.load_json(sg_json)
    assert len(loaded_sg.nodes) == len(graph.nodes)
    assert len(loaded_sg.edges) == len(graph.edges)

    # Embedded in SpatialMapPackage
    from spaceteknopolivision.spatial.contracts import CoordinateFrameId
    pg = PoseGraph()
    cam_frame = CoordinateFrameId("camera")
    world_frame = CoordinateFrameId("world")
    t = Transform3D.identity(cam_frame, world_frame)
    pg.add_node(1, t)
    pkg = SpatialMapPackage(
        map_id="apartment_scene_01",
        current_revision=1,
        pose_graph=pg,
        scene_graph=graph,
    )

    pkg_path = tmp_path / "map_with_scene.stvsmap"
    SpatialMapStore.save_map(pkg, pkg_path)

    loaded_pkg = SpatialMapStore.load_map(pkg_path)
    assert loaded_pkg.scene_graph is not None
    assert len(loaded_pkg.scene_graph.nodes) == len(graph.nodes)
    assert loaded_pkg.scene_graph.nodes["room_living"].confirmed_label.label == "Salon"


def test_cli_inspect_scene_and_query_relations(tmp_path: Path):
    graph = SemanticSceneGraph(revision=1)
    graph.add_surface("table", "Table", center=(0.0, 2.0, 0.75), extent_x=1.2, extent_y=0.8)
    # Box A: phone at (-0.2, 2.0, 0.77)
    # Box B: mug at (+0.2, 2.0, 0.80)
    graph.add_entity("phone", "Phone", bbox=BoundingBox3D(center=(-0.2, 2.0, 0.77), extents=(0.1, 0.05, 0.01)), surface_id="table")
    graph.add_entity("mug", "Mug", bbox=BoundingBox3D(center=(0.2, 2.0, 0.80), extents=(0.08, 0.08, 0.08)), surface_id="table")

    sg_file = tmp_path / "cli_test_scene.json"
    graph.save_json(sg_file)

    # 1. CLI inspect-scene
    cmd_inspect = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "slam",
        "map",
        "inspect-scene",
        "--map",
        str(sg_file),
        "--ascii",
        "--mermaid",
    ]
    res_inspect = subprocess.run(cmd_inspect, capture_output=True, text=True, check=True)
    assert "Semantic Scene Graph" in res_inspect.stdout
    assert "Entities" in res_inspect.stdout
    assert "graph TD" in res_inspect.stdout

    # 2. CLI query-relations facing forward (yaw = 0.0 deg)
    cmd_query_0 = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "slam",
        "map",
        "query-relations",
        "--map",
        str(sg_file),
        "--source-entity",
        "phone",
        "--target-entity",
        "mug",
        "--reference-frame",
        "CAMERA",
        "--camera-yaw-deg",
        "0.0",
    ]
    res_query_0 = subprocess.run(cmd_query_0, capture_output=True, text=True, check=True)
    assert "LEFT_OF" in res_query_0.stdout

    # 3. CLI query-relations facing backward (yaw = 180.0 deg) -> Inverted!
    cmd_query_180 = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "slam",
        "map",
        "query-relations",
        "--map",
        str(sg_file),
        "--source-entity",
        "phone",
        "--target-entity",
        "mug",
        "--reference-frame",
        "CAMERA",
        "--camera-yaw-deg",
        "180.0",
    ]
    res_query_180 = subprocess.run(cmd_query_180, capture_output=True, text=True, check=True)
    assert "RIGHT_OF" in res_query_180.stdout
