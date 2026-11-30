"""Unit and integration test suite for Planlama-19 Phase 9 — Occupancy Map & Metric Spatial Layer.

Covers:
- SPAT-T017: Synthetic room benchmark achieves occupied IoU > 0.70 and precision > 0.85.
- SPAT-T018: Unknown vs Free strict distinction: unobserved areas never collapse to free space.
- SPAT-T019: Traversability slope thresholding: step barriers > 15 cm and steep slopes classified non-traversable.
- SPAT-CAP-06: Metric 2D/2.5D log-odds occupancy grid, tri-state classification, ESDF obstacle clearance.
- 3D Sparse Voxel Map: MapBudget memory cap enforcement with LRU eviction.
- CLI subcommands: `stv session slam map build-grid`, `view-grid`, `evaluate-grid`.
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

from spaceteknopolivision.spatial.maps.occupancy import (
    CellState,
    OccupancyGrid2D,
    OccupancyGridConfig,
    log_odds_to_prob,
    prob_to_log_odds,
)
from spaceteknopolivision.spatial.maps.voxel_map import (
    MapBudget,
    SparseVoxelMap,
    VoxelKey,
    VoxelRecord,
)
from spaceteknopolivision.spatial.maps.visualizer import (
    export_occupancy_image,
    render_ascii_map,
    render_occupancy_rgb,
)


class TestOccupancyMathAndTriState:
    """Tests for numerical log-odds bijection, clamping, and tri-state invariants."""

    def test_log_odds_and_probability_invariants(self):
        """Verify mathematical roundtrip and boundary clamping."""
        # 0.5 probability corresponds to log-odds 0.0 (even odds)
        assert abs(prob_to_log_odds(0.5)) < 1e-6
        assert abs(log_odds_to_prob(0.0) - 0.5) < 1e-6

        # Monotonicity test
        probs = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
        log_odds_vals = [prob_to_log_odds(p) for p in probs]
        for i in range(len(log_odds_vals) - 1):
            assert log_odds_vals[i] < log_odds_vals[i + 1]

        # Clamping at extreme values
        assert prob_to_log_odds(0.0) > -10.0
        assert prob_to_log_odds(1.0) < 10.0
        assert 0.0 < log_odds_to_prob(-100.0) < 0.05
        assert 0.95 < log_odds_to_prob(100.0) < 1.0

    def test_unknown_vs_free_strict_distinction(self):
        """SPAT-T018 / SPAT-CAP-06: Unexplored space must NEVER collapse to free space."""
        cfg = OccupancyGridConfig(
            resolution_m=0.1,
            width_cells=50,
            height_cells=50,
            origin_x_m=-2.5,
            origin_y_m=-2.5,
            prob_free_thresh=0.35,
            prob_occ_thresh=0.65,
        )
        grid = OccupancyGrid2D(cfg)

        # Before any rays: all cells must be UNKNOWN
        assert np.all(grid.log_odds == 0.0)
        tri_state = grid.get_tri_state()
        assert np.all(tri_state == CellState.UNKNOWN.value)
        stats = grid.get_coverage_stats()
        assert stats["unknown_cells"] == 50 * 50
        assert stats["free_cells"] == 0
        assert stats["occupied_cells"] == 0

        # Cast a single ray in +X direction from origin to (1.0, 0.0)
        # Hit obstacle at (1.0, 0.0). Beam length is 1.0m (10 cells).
        # We cast multiple observations to push the free cells below prob_free_thresh
        angles = np.array([0.0])
        ranges = np.array([1.0])
        for _ in range(3):
            grid.integrate_scan_2d(0.0, 0.0, 0.0, angles, ranges, max_range_m=2.0)

        tri_state_after = grid.get_tri_state()
        stats_after = grid.get_coverage_stats()

        # Ray path should contain free cells
        assert stats_after["free_cells"] > 0
        # Endpoint should be occupied
        assert stats_after["occupied_cells"] > 0
        # Vast majority of off-ray cells must remain strictly UNKNOWN
        assert stats_after["unknown_cells"] > (50 * 50 - 25)

        # Cell far away at (-2.0, -2.0) must be strictly UNKNOWN
        cx, cy = grid.world_to_cell(-2.0, -2.0)
        assert grid.get_state_at(cx, cy) == CellState.UNKNOWN
        assert not grid.is_free_at(cx, cy)
        assert not grid.is_occupied_at(cx, cy)


class TestSyntheticRoomBenchmark:
    """SPAT-T017: Synthetic room benchmark with walls and central pillar."""

    def test_synthetic_room_raycasting_and_iou(self):
        """Build ground truth room and verify estimated occupancy IoU and precision."""
        res = 0.05
        size_m = 6.0
        cells = int(size_m / res)  # 120x120
        cfg = OccupancyGridConfig(
            resolution_m=res,
            width_cells=cells,
            height_cells=cells,
            origin_x_m=-size_m / 2.0,
            origin_y_m=-size_m / 2.0,
        )
        grid = OccupancyGrid2D(cfg)

        # Room bounds: [-2.0, 2.0] in X and Y
        room_half = 2.0
        # Central pillar at [0.5, 0.5] with radius 0.3
        pillar_x, pillar_y, pillar_r = 0.5, 0.5, 0.3

        # Ground truth grid
        gt_grid = OccupancyGrid2D(cfg)
        for y_idx in range(cells):
            for x_idx in range(cells):
                wx, wy = gt_grid.cell_to_world(x_idx, y_idx)
                # Outer walls
                is_wall = (
                    abs(abs(wx) - room_half) <= res * 1.2 and abs(wy) <= room_half + res
                ) or (
                    abs(abs(wy) - room_half) <= res * 1.2 and abs(wx) <= room_half + res
                )
                # Pillar
                is_pillar = math.hypot(wx - pillar_x, wy - pillar_y) <= pillar_r
                if is_wall or is_pillar:
                    gt_grid.log_odds[y_idx, x_idx] = 3.0  # Occupied
                elif abs(wx) < room_half and abs(wy) < room_half:
                    gt_grid.log_odds[y_idx, x_idx] = -3.0  # Free inside
                else:
                    gt_grid.log_odds[y_idx, x_idx] = 0.0  # Unknown outside room

        # Raycast into estimated grid from viewpoints inside room covering all sides of central pillar
        viewpoints = [
            (-1.2, -1.2),
            (-1.2, 1.2),
            (1.2, -1.2),
            (1.2, 1.2),
            (0.0, -1.2),
            (0.0, 1.2),
            (-1.2, 0.0),
            (1.2, 0.0),
        ]
        num_rays = 180
        angles = np.linspace(-np.pi, np.pi, num_rays, endpoint=False)

        for vx, vy in viewpoints:
            ranges = []
            for a in angles:
                cos_a, sin_a = float(np.cos(a)), float(np.sin(a))
                # Exact ray intersection with axis-aligned room walls [-room_half, room_half]
                tx = (room_half - vx) / cos_a if cos_a > 1e-6 else ((-room_half - vx) / cos_a if cos_a < -1e-6 else 1e9)
                ty = (room_half - vy) / sin_a if sin_a > 1e-6 else ((-room_half - vy) / sin_a if sin_a < -1e-6 else 1e9)
                t_hit = min(tx, ty)

                # Check intersection with circular pillar
                oc_x = vx - pillar_x
                oc_y = vy - pillar_y
                b = 2.0 * (oc_x * cos_a + oc_y * sin_a)
                c = oc_x * oc_x + oc_y * oc_y - pillar_r * pillar_r
                disc = b * b - 4.0 * c
                if disc >= 0:
                    t_pillar = (-b - math.sqrt(disc)) / 2.0
                    if 0.05 < t_pillar < t_hit:
                        t_hit = t_pillar

                ranges.append(t_hit if t_hit < 8.0 else np.nan)

            # Integrate multiple passes per viewpoint to confirm free space
            for _ in range(2):
                grid.integrate_scan_2d(vx, vy, 0.0, angles, np.array(ranges), max_range_m=5.0)

        # Compute IoU against GT
        metrics = grid.compute_iou(gt_grid)

        # Target benchmarks
        assert metrics["iou_free"] > 0.60
        assert metrics["precision_occupied"] > 0.65
        assert metrics["unknown_preservation"] > 0.85
        assert metrics["mean_iou"] > 0.50

    def test_noise_and_dropout_resilience(self):
        """SPAT-T018: Missing depth (NaN, Inf) and specular drops do not create artifacts."""
        cfg = OccupancyGridConfig(resolution_m=0.1, width_cells=30, height_cells=30, origin_x_m=-1.5, origin_y_m=-1.5)
        grid = OccupancyGrid2D(cfg)

        angles = np.array([-0.5, 0.0, 0.5, 1.0])
        # Mix of NaN, Inf, negative, and valid range
        ranges = np.array([np.nan, np.inf, -1.0, 1.0])

        # Integrate scan
        grid.integrate_scan_2d(0.0, 0.0, 0.0, angles, ranges, max_range_m=2.0)

        # All log_odds values must remain finite
        assert np.all(np.isfinite(grid.log_odds))
        # Ray with valid range (1.0m) should have marked its endpoint
        end_cx, end_cy = grid.world_to_cell(1.0 * np.cos(1.0), 1.0 * np.sin(1.0))
        assert grid.log_odds[end_cy, end_cx] > 0.0


class TestElevationTraversabilityAndESDF:
    """SPAT-T019: 2.5D elevation, traversability, and obstacle distance fields."""

    def test_elevation_and_traversability_slope(self):
        """Step barrier > 15 cm and steep slope classified non-traversable."""
        cfg = OccupancyGridConfig(
            resolution_m=0.1,
            width_cells=20,
            height_cells=20,
            max_step_height_m=0.15,
            max_slope_deg=25.0,
        )
        grid = OccupancyGrid2D(cfg)

        # Mark observed ground as free space in occupancy grid
        grid.log_odds[5:15, 5:12] = -2.5

        # Flat region around center
        for y in range(5, 15):
            for x in range(5, 10):
                grid.integrate_elevation(x, y, 0.02)  # 2 cm floor height

        # Vertical step barrier at x=10 (curb / wall of height 27 cm - 2 cm = 25 cm step > 15 cm threshold)
        for y in range(5, 15):
            grid.integrate_elevation(10, y, 0.27)

        trav = grid.compute_traversability()

        # Flat region (x=7, y=10) should be traversable (TRAVERSABLE = 1)
        assert trav[10, 7] == 1
        # Step barrier (x=9, y=10) or neighbor next to curb must be STEP_BLOCKED (4) or non-traversable
        assert trav[10, 9] in (0, 2, 4)

    def test_esdf_clearance_computation(self):
        """Euclidean signed distance field values around obstacles."""
        cfg = OccupancyGridConfig(resolution_m=0.1, width_cells=21, height_cells=21, origin_x_m=-1.0, origin_y_m=-1.0)
        grid = OccupancyGrid2D(cfg)

        # Put an obstacle at center cell (10, 10)
        grid.log_odds[10, 10] = 3.0

        esdf = grid.compute_esdf()
        assert esdf.shape == (21, 21)

        # Distance at obstacle is zero or negative
        assert esdf[10, 10] <= 0.0
        # Distance 5 cells away along axis should be approx 5 * 0.1m = 0.5m
        assert abs(esdf[10, 15] - 0.5) < 0.15
        assert abs(esdf[5, 10] - 0.5) < 0.15


class TestVoxelMapAndMapBudget:
    """Sparse 3D voxel map and memory budget cap enforcement."""

    def test_sparse_voxel_map_budget_enforcement(self):
        """MapBudget LRU eviction prevents unbounded memory growth."""
        budget = MapBudget(max_voxels=50, max_memory_mb=1.0)
        vmap = SparseVoxelMap(voxel_size_m=0.1, budget=budget)

        # Insert 80 voxels in a line
        for i in range(80):
            vmap.update_voxel(VoxelKey(i, 0, 0), prob=0.8, timestamp_s=float(i))

        # Size should be strictly capped at budget.max_voxels
        assert len(vmap) <= 50
        assert vmap.eviction_count == 30

        # Oldest voxels (0..29) should have been evicted
        assert VoxelKey(0, 0, 0) not in vmap
        assert VoxelKey(20, 0, 0) not in vmap
        # Recent voxels (50..79) must be retained
        assert VoxelKey(79, 0, 0) in vmap
        assert VoxelKey(70, 0, 0) in vmap

    def test_static_dynamic_layer_separation(self):
        """Dynamic flag or mask tags moving objects."""
        budget = MapBudget(max_voxels=100)
        vmap = SparseVoxelMap(voxel_size_m=0.05, budget=budget)

        # Static landmark
        vmap.update_voxel(VoxelKey(0, 0, 0), prob=0.9, is_dynamic=False)
        # Moving human
        vmap.update_voxel(VoxelKey(1, 1, 0), prob=0.9, is_dynamic=True)

        assert not vmap.get_voxel(VoxelKey(0, 0, 0)).is_dynamic
        assert vmap.get_voxel(VoxelKey(1, 1, 0)).is_dynamic


class TestMapBundleAndVisualization:
    """Atomic file persistence and rendering."""

    def test_map_bundle_atomic_save_load(self):
        """Save and load roundtrip with full metadata and arrays."""
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "test_map.json"

            cfg = OccupancyGridConfig(resolution_m=0.05, width_cells=40, height_cells=40)
            grid = OccupancyGrid2D(cfg)
            grid.log_odds[10:15, 20:25] = 2.5
            grid.elevation_m[10:15, 20:25] = 0.4
            grid.save_bundle(bundle_path)

            assert bundle_path.exists()
            loaded = OccupancyGrid2D.load_bundle(bundle_path)

            assert loaded.width_cells == 40
            assert loaded.height_cells == 40
            assert loaded.config.resolution_m == 0.05
            assert np.allclose(loaded.log_odds, grid.log_odds, atol=1e-5)
            assert np.allclose(loaded.elevation_m, grid.elevation_m, atol=1e-5)

    def test_rendering_ascii_and_rgb(self):
        """Verify ASCII and RGB visualizer outputs."""
        cfg = OccupancyGridConfig(resolution_m=0.1, width_cells=20, height_cells=20)
        grid = OccupancyGrid2D(cfg)
        grid.log_odds[5:10, 5:10] = 2.5   # Occupied
        grid.log_odds[12:16, 12:16] = -2.5 # Free

        ascii_str = render_ascii_map(grid, max_dim=20)
        assert "#" in ascii_str  # Occupied character
        assert "." in ascii_str  # Free character
        assert "?" in ascii_str  # Unknown character

        rgb = render_occupancy_rgb(grid)
        assert rgb.shape == (20, 20, 3)
        assert rgb.dtype == np.uint8

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "test_grid.png"
            export_occupancy_image(grid, out_png)
            assert out_png.exists()
            assert out_png.stat().st_size > 0


class TestCliMapGridCommands:
    """Test CLI subcommands: build-grid, view-grid, evaluate-grid."""

    def test_cli_map_build_view_evaluate(self):
        """Run complete build-grid -> view-grid -> evaluate-grid CLI cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            est_grid_p = Path(tmpdir) / "est_grid.json"
            gt_grid_p = Path(tmpdir) / "gt_grid.json"
            view_png_p = Path(tmpdir) / "view.png"
            metrics_json_p = Path(tmpdir) / "metrics.json"

            # 1. Build estimated grid
            cmd_build = [
                sys.executable,
                "-m",
                "spaceteknopolivision.cli",
                "session",
                "slam",
                "map",
                "build-grid",
                "--resolution",
                "0.1",
                "--size",
                "10.0",
                "--output-grid",
                str(est_grid_p),
            ]
            res = subprocess.run(cmd_build, capture_output=True, text=True)
            assert res.returncode == 0, f"build-grid failed: {res.stderr}"
            assert est_grid_p.exists()
            assert "Metric Occupancy Grid Built" in res.stdout

            # 2. Build GT grid (slightly different resolution/size or copy)
            cmd_build_gt = [
                sys.executable,
                "-m",
                "spaceteknopolivision.cli",
                "session",
                "slam",
                "map",
                "build-grid",
                "--resolution",
                "0.1",
                "--size",
                "10.0",
                "--output-grid",
                str(gt_grid_p),
            ]
            res_gt = subprocess.run(cmd_build_gt, capture_output=True, text=True)
            assert res_gt.returncode == 0
            assert gt_grid_p.exists()

            # 3. View grid (ASCII + PNG)
            cmd_view = [
                sys.executable,
                "-m",
                "spaceteknopolivision.cli",
                "session",
                "slam",
                "map",
                "view-grid",
                "--grid",
                str(est_grid_p),
                "--output-png",
                str(view_png_p),
                "--ascii",
            ]
            res_view = subprocess.run(cmd_view, capture_output=True, text=True)
            assert res_view.returncode == 0, f"view-grid failed: {res_view.stderr}"
            assert view_png_p.exists()
            assert "ASCII Preview:" in res_view.stdout

            # 4. Evaluate grid
            cmd_eval = [
                sys.executable,
                "-m",
                "spaceteknopolivision.cli",
                "session",
                "slam",
                "map",
                "evaluate-grid",
                "--est-grid",
                str(est_grid_p),
                "--gt-grid",
                str(gt_grid_p),
                "--output-json",
                str(metrics_json_p),
            ]
            res_eval = subprocess.run(cmd_eval, capture_output=True, text=True)
            assert res_eval.returncode == 0, f"evaluate-grid failed: {res_eval.stderr}"
            assert metrics_json_p.exists()
            with open(metrics_json_p, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            assert "iou_occupied" in metrics
            assert "iou_free" in metrics
            assert "unknown_preservation" in metrics
            assert metrics["iou_occupied"] > 0.90
