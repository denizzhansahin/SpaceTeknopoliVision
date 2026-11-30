"""Unit tests for Phase 14: 3D World Viewer and Export Pipeline.

Conforms to Planlama-19 Section 14.4, Section 18.7, Section 24 Faz 14 & ADR-0015:
- Multi-panel coordination (2D map, 3D world, entity inspector, scene graph);
- Timeline scrubber, frame stepping, dropped frame indicator, loop closure revision diff;
- Bounded memory downsampling and point capping (SPAT-T024);
- Stanford PLY export (ASCII & Binary Little-Endian);
- Standalone self-contained interactive HTML generator;
- Full CLI integration (session viewer & session slam map).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.spatial.contracts import (
    CoordinateFrameId,
    EntityId,
    EntityRecord,
    IdentityStatus,
    MapId,
    MapRevision,
    MapRevisionId,
    Transform3D,
)
from spaceteknopolivision.spatial.entities.store import EntityStore
from spaceteknopolivision.spatial.entities.object_3d import (
    BoundingBox3D,
    ObjectGeometry3D,
    SurfelPoint,
    ViewpointCoverageTracker,
)
from spaceteknopolivision.spatial.maps.topological_graph import (
    PassageEdge,
    PlaceNode,
    PlaceType,
    TopologicalPlaceGraph,
)
from spaceteknopolivision.spatial.scene_graph import (
    EdgeType,
    SceneEdge,
    SemanticSceneGraph,
)
from spaceteknopolivision.spatial.slam.map_store import (
    SpatialMapPackage,
    SpatialMapStore,
)
from spaceteknopolivision.spatial.slam.pose_graph import (
    PoseGraph,
    PoseGraphNode,
)
from spaceteknopolivision.spatial.viewer import (
    InteractiveViewerGenerator,
    MemoryBudgetConfig,
    PanelVisibility,
    RevisionDelta,
    SceneExporter,
    SnapshotBuilder,
    TimelineFrame,
    TimelineScrubber,
    ViewerConfig,
    ViewerTheme,
    WorldStateSnapshot,
    downsample_point_cloud,
)


def test_schema_and_config_roundtrip():
    cfg = ViewerConfig(
        title="Custom Test Viewer",
        theme=ViewerTheme.DARK,
        panels=PanelVisibility(show_2d_map=True, show_scene_graph=False),
        budget=MemoryBudgetConfig(max_scene_points=50000, downsample_voxel_m=0.01),
        metric_grid_step_m=0.5,
    )
    d = cfg.to_dict()
    assert d["title"] == "Custom Test Viewer"
    assert d["panels"]["show_scene_graph"] is False
    assert d["budget"]["max_scene_points"] == 50000

    restored = ViewerConfig.from_dict(d)
    assert restored.title == cfg.title
    assert restored.panels.show_scene_graph == cfg.panels.show_scene_graph
    assert restored.budget.max_scene_points == cfg.budget.max_scene_points


def test_snapshot_building_from_package_and_store(tmp_path: Path):
    # 1. Setup PoseGraph
    frame_cam = CoordinateFrameId.camera()
    frame_world = CoordinateFrameId.WORLD
    graph = PoseGraph()
    for i in range(5):
        t3d = Transform3D.from_quaternion(
            [1.0, 0.0, 0.0, 0.0],
            [float(i) * 0.5, float(i) * 0.2, 0.0],
            from_frame=frame_cam,
            to_frame=frame_world,
            timestamp_ns=i * 100_000_000,
        )
        graph.add_node(i, i, t3d)

    # 2. Setup Topological Graph
    topo = TopologicalPlaceGraph()
    topo.add_node(PlaceNode("place_0", PlaceType.ROOM, pose_xy=(0.0, 0.0), semantic_label="Living Room"))
    topo.add_node(PlaceNode("place_1", PlaceType.ROOM, pose_xy=(2.5, 0.0), semantic_label="Kitchen"))
    topo.add_edge(PassageEdge("e01", "place_0", "place_1", length_m=2.5))

    # 3. Setup Scene Graph
    sg = SemanticSceneGraph()
    sg.add_edge(SceneEdge("e1", "cup_01", "table_01", EdgeType.ON_TOP_OF, confidence=0.92))

    # 4. Map Package
    rev = MapRevision(
        revision_id=MapRevisionId(MapId("test_living_room"), 1),
        created_at_ns=200_000_000,
        reason="Loop closure corrected corridor",
    )
    pkg = SpatialMapPackage(
        map_id="test_living_room",
        current_revision=1,
        pose_graph=graph,
        topological_graph=topo,
        scene_graph=sg,
        revisions=[rev],
    )

    # 5. EntityStore with 3D surfels
    db_path = tmp_path / "entities.db"
    store = EntityStore(str(db_path))
    eid = EntityId("cup_01")
    rec = EntityRecord(
        entity_id=eid,
        canonical_label="Coffee Cup",
        identity_status=IdentityStatus.CONFIRMED,
    )
    store.register_entity(rec)

    # Add 3D geometry
    geom = ObjectGeometry3D("cup_01", voxel_size_m=0.005)
    pts = np.array([[float(j) * 0.01, 0.0, 0.0] for j in range(20)], dtype=np.float32)
    cols = np.array([[255, 0, 0] for _ in range(20)], dtype=np.uint8)
    geom.fuse_points(pts, colors=cols)
    store.save_3d_geometry("cup_01", geom)

    # Build Snapshot
    snapshot = SnapshotBuilder.build_from_package(pkg, store)

    assert snapshot.map_id == "test_living_room"
    assert snapshot.current_revision == 1
    assert len(snapshot.keyframes) == 5
    assert len(snapshot.topological_nodes) == 2
    assert len(snapshot.topological_edges) == 1
    assert len(snapshot.scene_graph_relations) == 1
    assert len(snapshot.entities) == 1

    ent = snapshot.entities[0]
    assert ent.entity_id == "cup_01"
    assert ent.canonical_name == "Coffee Cup"
    assert ent.status == "CONFIRMED"
    assert len(ent.surfels) == 20
    assert ent.bounding_box_3d is not None

    # Serialization roundtrip
    s_dict = snapshot.to_dict()
    restored = WorldStateSnapshot.from_dict(s_dict)
    assert restored.map_id == snapshot.map_id
    assert len(restored.keyframes) == len(snapshot.keyframes)
    assert len(restored.entities) == len(snapshot.entities)


def test_timeline_scrubber_and_loop_closure_deltas():
    scrubber = TimelineScrubber()
    for i in range(10):
        is_drop = (i == 3)
        rev_id = 1 if i == 5 else None
        delta = 0.15 if i == 5 else 0.0
        scrubber.add_frame(
            frame_index=i,
            timestamp_ns=i * 33_333_333,
            dt_ms=33.33,
            is_dropped=is_drop,
            revision_id=rev_id,
            delta_transform_norm=delta,
            pose_xyz=[float(i) * 0.1, 0.0, 0.0],
        )

    assert scrubber.total_frames == 10
    assert scrubber.dropped_frames_count == 1

    rev_events = scrubber.get_revision_events()
    assert len(rev_events) == 1
    assert rev_events[0]["revision_id"] == 1
    assert rev_events[0]["delta_transform_norm"] == 0.15

    # Stepping controls
    assert scrubber.current_index == 0
    scrubber.step_forward(2)
    assert scrubber.current_index == 2
    assert scrubber.current_frame.frame_index == 2

    scrubber.seek(8)
    assert scrubber.current_index == 8
    scrubber.step_backward(3)
    assert scrubber.current_index == 5
    assert scrubber.current_frame.revision_id == 1

    scrubber.play()
    assert scrubber.is_playing is True
    scrubber.pause()
    assert scrubber.is_playing is False


def test_bounded_memory_downsampling():
    pts = []
    # 500 points in a small 0.04m box
    for i in range(500):
        pts.append({
            "x": (i % 10) * 0.004,
            "y": ((i // 10) % 10) * 0.004,
            "z": (i // 100) * 0.008,
            "r": 100,
            "g": 150,
            "b": 200,
            "entity_id": 1,
        })

    # Downsample with 0.02m voxel
    downsampled = downsample_point_cloud(pts, voxel_size_m=0.02)
    assert len(downsampled) < 50
    assert len(downsampled) > 0


def test_scene_exporter_ply_and_json(tmp_path: Path):
    graph = PoseGraph()
    t3d = Transform3D.identity(CoordinateFrameId.camera(), CoordinateFrameId.WORLD)
    graph.add_node(0, 0, t3d)
    pkg = SpatialMapPackage(map_id="ply_test", current_revision=0, pose_graph=graph)

    snapshot = SnapshotBuilder.build_from_package(pkg)

    # ASCII PLY
    ply_ascii = tmp_path / "scene_ascii.ply"
    assert SceneExporter.export_scene_ply(snapshot, ply_ascii, binary=False) is True
    assert ply_ascii.exists()
    content_ascii = ply_ascii.read_text(encoding="utf-8")
    assert content_ascii.startswith("ply\n")
    assert "format ascii 1.0" in content_ascii
    assert "element vertex" in content_ascii
    assert "end_header" in content_ascii

    # Binary PLY
    ply_bin = tmp_path / "scene_bin.ply"
    assert SceneExporter.export_scene_ply(snapshot, ply_bin, binary=True) is True
    assert ply_bin.exists()
    raw_bin = ply_bin.read_bytes()
    assert raw_bin.startswith(b"ply\n")
    assert b"format binary_little_endian 1.0" in raw_bin

    # JSON Summary
    json_path = tmp_path / "summary.json"
    assert SceneExporter.export_summary_json(snapshot, json_path) is True
    assert json_path.exists()
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["map_id"] == "ply_test"
    assert summary["keyframes_count"] == 1


def test_interactive_html_generation(tmp_path: Path):
    graph = PoseGraph()
    t3d = Transform3D.identity(CoordinateFrameId.camera(), CoordinateFrameId.WORLD)
    graph.add_node(0, 0, t3d)
    pkg = SpatialMapPackage(map_id="html_test", current_revision=0, pose_graph=graph)
    snapshot = SnapshotBuilder.build_from_package(pkg)

    html = InteractiveViewerGenerator.generate_html(snapshot)
    assert "<!DOCTYPE html>" in html
    assert "SpaceTeknopoliVision 3D World Viewer" in html
    assert 'id="canvas2d"' in html
    assert 'id="canvas3d"' in html
    assert 'id="entityList"' in html
    assert 'id="timelineSlider"' in html
    assert "SNAPSHOT =" in html

    html_file = tmp_path / "viewer.html"
    assert InteractiveViewerGenerator.export_html_file(snapshot, html_file) is True
    assert html_file.exists()
    assert len(html_file.read_text(encoding="utf-8")) > 500


def test_cli_viewer_commands(tmp_path: Path):
    # Prepare map package file
    graph = PoseGraph()
    t3d = Transform3D.identity(CoordinateFrameId.camera(), CoordinateFrameId.WORLD)
    graph.add_node(0, 0, t3d)
    pkg = SpatialMapPackage(map_id="cli_map", current_revision=2, pose_graph=graph)
    map_path = tmp_path / "test.stvsmap"
    SpatialMapStore.save_map(pkg, map_path)

    out_html = tmp_path / "cli_view.html"
    out_ply = tmp_path / "cli_scene.ply"
    out_json = tmp_path / "cli_insp.json"

    import sys
    python_bin = sys.executable

    # 1. session viewer export-html
    res = subprocess.run(
        [python_bin, "-m", "spaceteknopolivision.cli", "session", "viewer", "export-html", "--map", str(map_path), "--output", str(out_html)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_html.exists()
    assert "STV 3D World Viewer Export" in res.stdout

    # 2. session viewer export-scene-ply
    res = subprocess.run(
        [python_bin, "-m", "spaceteknopolivision.cli", "session", "viewer", "export-scene-ply", "--map", str(map_path), "--output", str(out_ply), "--binary"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_ply.exists()
    assert "STV Unified Scene PLY Export" in res.stdout

    # 3. session viewer inspect
    res = subprocess.run(
        [python_bin, "-m", "spaceteknopolivision.cli", "session", "viewer", "inspect", "--map", str(map_path), "--output-json", str(out_json)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_json.exists()
    assert "STV Multi-Panel Viewer Snapshot" in res.stdout

    # 4. slam map export-viewer (shortcut)
    out_map_html = tmp_path / "map_view.html"
    res = subprocess.run(
        [python_bin, "-m", "spaceteknopolivision.cli", "session", "slam", "map", "export-viewer", "--map", str(map_path), "--output", str(out_map_html)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_map_html.exists()
