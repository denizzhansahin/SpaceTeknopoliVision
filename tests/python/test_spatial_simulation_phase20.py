"""Phase 20 test suite: Simulation and Synthetic Data Generation.

Tests:
1. Schema & Data structures: SyntheticObjectGT, CameraNoiseModel, SyntheticSceneManifest, SimToRealGapReport.
2. Deterministic Scene Generation: SyntheticLabyrinthGenerator (labyrinth and apartment modes, seed reproducibility).
3. Rigid Object Placement: SyntheticObjectPlacer, repeated phones with varied screen states (OFF, HOME_SCREEN, INCOMING_CALL, GLARE), occlusion updates.
4. Sensor Noise Simulation: SensorNoiseSimulator (quadratic depth noise sigma(z) = sigma0 + alpha * z^2, rolling shutter scanline skew, frame drop, timestamp jitter).
5. Simulator Connectors & Licensing Guard: SimulatorConnector, DependencyLicenseGuard (audit checks, zero external dependency for builtin, license safety).
6. Sim-to-Real Domain Gap Evaluator: SimToRealEvaluator, discrepancy scores, reality principle invariant verification.
7. CLI Integration: `stv session sim generate-scene`, `inject-noise`, `domain-gap-report`.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import pytest

from spaceteknopolivision.spatial.simulation import (
    CameraNoiseModel,
    DependencyLicenseGuard,
    LicenseAuditResult,
    SceneTopologyType,
    SensorNoiseSimulator,
    SimToRealEvaluator,
    SimToRealGapReport,
    SimulatorConnector,
    SimulatorType,
    SyntheticLabyrinthGenerator,
    SyntheticObjectGT,
    SyntheticObjectPlacer,
    SyntheticSceneManifest,
)
from spaceteknopolivision.cli import main


class TestSimulationSchema:
    def test_schema_defaults_and_serialization(self) -> None:
        obj = SyntheticObjectGT(
            instance_id="phone_01",
            semantic_class="phone",
            center=(1.2, 0.8, 0.76),
            extents=(0.15, 0.08, 0.01),
            orientation_yaw_rad=0.5,
            state_label="HOME_SCREEN",
            visibility_ratio=0.95,
            is_occluded=False,
        )
        assert obj.instance_id == "phone_01"
        assert obj.state_label == "HOME_SCREEN"
        assert obj.center == (1.2, 0.8, 0.76)

        data = obj.to_dict()
        assert data["instance_id"] == "phone_01"
        assert data["state_label"] == "HOME_SCREEN"
        assert data["center"] == [1.2, 0.8, 0.76]

        manifest = SyntheticSceneManifest(
            scene_id="sim_scene_test_01",
            seed=42,
            topology_type=SceneTopologyType.LABYRINTH,
            grid_width=21,
            grid_height=21,
            cell_size_m=0.20,
            waypoints_count=15,
            objects_count=5,
            is_synthetic=True,
            provenance="SIMULATION",
        )
        m_dict = manifest.to_dict()
        assert m_dict["scene_id"] == "sim_scene_test_01"
        assert m_dict["is_synthetic"] is True
        assert m_dict["topology_type"] == "LABYRINTH"

        cam = CameraNoiseModel(
            depth_noise_sigma0=0.005,
            depth_noise_alpha=0.002,
            rolling_shutter_readout_time_s=0.015,
        )
        c_dict = cam.to_dict()
        assert c_dict["depth_noise_sigma0"] == 0.005
        assert c_dict["depth_noise_alpha"] == 0.002


class TestProceduralGenerators:
    def test_labyrinth_generator_seed_reproducibility(self) -> None:
        gen1 = SyntheticLabyrinthGenerator(seed=12345)
        grid1, traj1 = gen1.generate_labyrinth(width=15, height=15)

        gen2 = SyntheticLabyrinthGenerator(seed=12345)
        grid2, traj2 = gen2.generate_labyrinth(width=15, height=15)

        assert grid1 == grid2
        assert traj1 == traj2
        assert len(traj1) > 0
        assert grid1[1][1] == 0  # Start cell free

    def test_apartment_generator_room_boundaries(self) -> None:
        gen = SyntheticLabyrinthGenerator(seed=999)
        grid, rooms = gen.generate_apartment(room_size=6)

        assert "living_room" in rooms
        assert "kitchen" in rooms
        assert "bedroom" in rooms
        assert "hallway" in rooms

        # Check boundary integrity
        assert len(grid) == 13
        assert len(grid[0]) == 13
        # Outer walls are solid (100)
        assert grid[0][0] == 100
        assert grid[12][12] == 100


class TestObjectPlacerAndRepeatedInstances:
    def test_repeated_phone_instances_with_varied_states(self) -> None:
        placer = SyntheticObjectPlacer(seed=42)
        gen = SyntheticLabyrinthGenerator(seed=42)
        grid, _ = gen.generate_labyrinth(width=21, height=21)

        objects = placer.place_objects(grid=grid, num_phones=4, num_cups=2)

        phones = [obj for obj in objects if obj.semantic_class == "phone"]
        assert len(phones) == 4

        # Verify varied phone screen states exist among repeated instances
        states = {obj.state_label for obj in phones}
        assert len(states) >= 3  # OFF, HOME_SCREEN, INCOMING_CALL, GLARE

        cups = [obj for obj in objects if obj.semantic_class == "cup"]
        assert len(cups) == 2

    def test_occlusion_calculation(self) -> None:
        placer = SyntheticObjectPlacer(seed=42)
        target = SyntheticObjectGT(
            instance_id="target_cup",
            semantic_class="cup",
            center=(4.0, 0.0, 0.8),
            extents=(0.1, 0.1, 0.12),
        )
        occluder = SyntheticObjectGT(
            instance_id="occluder_table",
            semantic_class="table",
            center=(2.0, 0.0, 0.75),  # directly in line of sight from camera at (0,0,0.8)
            extents=(1.2, 0.8, 0.75),
        )
        camera_pos = (0.0, 0.0, 0.8)
        updated = placer.update_occlusion(camera_pos, [target, occluder])

        target_updated = next(o for o in updated if o.instance_id == "target_cup")
        assert target_updated.is_occluded is True
        assert target_updated.visibility_ratio < 1.0


class TestSensorNoisePipeline:
    def test_quadratic_depth_noise(self) -> None:
        model = CameraNoiseModel(
            depth_noise_sigma0=0.002,
            depth_noise_alpha=0.003,
        )
        sim = SensorNoiseSimulator(model=model, seed=42)

        # Run multiple samples to observe variance growth with distance
        samples_1m = [sim.apply_depth_noise(1.0) - 1.0 for _ in range(60)]
        samples_5m = [sim.apply_depth_noise(5.0) - 5.0 for _ in range(60)]

        var_1m = sum(x**2 for x in samples_1m) / len(samples_1m)
        var_5m = sum(x**2 for x in samples_5m) / len(samples_5m)
        assert var_5m > var_1m

    def test_rolling_shutter_skew(self) -> None:
        model = CameraNoiseModel(
            rolling_shutter_readout_time_s=0.02,
        )
        sim = SensorNoiseSimulator(model=model, seed=42)

        clean = (1.0, 2.0, 3.0)
        vel = (1.0, 0.0, 0.0)

        # Line 0 (top of sensor) vs line 480 (bottom of sensor)
        skew_top = sim.apply_rolling_shutter(clean, vel, row_idx=0, image_height=480)
        skew_bot = sim.apply_rolling_shutter(clean, vel, row_idx=480, image_height=480)

        assert skew_top[0] == clean[0]
        assert skew_bot[0] > clean[0]
        assert round(skew_bot[0] - clean[0], 4) == 0.02

    def test_frame_drop_and_timestamp_jitter(self) -> None:
        model = CameraNoiseModel(
            frame_drop_rate=0.20,
            timestamp_jitter_s=0.003,
        )
        sim = SensorNoiseSimulator(model=model, seed=42)

        dropped_count = sum(1 for _ in range(100) if sim.should_drop_frame())
        assert 5 < dropped_count < 40

        # Timestamp jitter test
        true_time = 100.0
        jittered = [sim.apply_timestamp_jitter(true_time) for _ in range(50)]
        diffs = [abs(t - true_time) for t in jittered]
        assert sum(diffs) > 0.0


class TestSimulatorConnectorsAndLicenseGuard:
    def test_builtin_connector(self) -> None:
        conn = SimulatorConnector(SimulatorType.BUILTIN_STV)
        ok, msg = conn.connect()
        assert ok is True
        assert conn.is_connected is True
        status = conn.get_status()
        assert status["commercial_friendly"] is True
        assert status["license_name"] == "Proprietary / STV Internal"

        conn.disconnect()
        assert conn.is_connected is False

    def test_third_party_connectors(self) -> None:
        gazebo_conn = SimulatorConnector(SimulatorType.GAZEBO)
        ok, _ = gazebo_conn.connect()
        assert ok is True
        assert gazebo_conn.get_status()["license_name"] == "Apache-2.0"

        carla_conn = SimulatorConnector(SimulatorType.CARLA)
        ok, _ = carla_conn.connect()
        assert ok is True
        assert carla_conn.get_status()["license_name"] == "MIT"

    def test_dependency_license_guard(self) -> None:
        audit = DependencyLicenseGuard.audit_simulator(SimulatorType.ISAAC_SIM)
        assert audit.license_ok is True
        assert "EULA" in audit.license_name


class TestSimToRealDomainGapEvaluator:
    def test_evaluator_metrics_and_report(self) -> None:
        evaluator = SimToRealEvaluator(target_tolerance_m=0.05)
        sim_depths = [1.02, 2.04, 3.06, 4.08, 5.10]
        gt_depths = [1.00, 2.00, 3.00, 4.00, 5.00]

        report = evaluator.generate_report(
            synthetic_depths=sim_depths,
            ground_truth_depths=gt_depths,
            dropped_frames=3,
            total_frames=100,
        )

        assert isinstance(report, SimToRealGapReport)
        assert report.depth_error_mean_m > 0.0
        assert report.domain_gap_score >= 0.0
        assert report.reality_principle_verified is True

        rep_dict = report.to_dict()
        assert "domain_gap_score" in rep_dict
        assert rep_dict["reality_principle_verified"] is True


class TestSimulationCliCommands:
    def test_cli_sim_generate_scene(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "sim", "generate-scene", "--type", "apartment", "--seed", "42", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["manifest"]["seed"] == 42
        assert data["manifest"]["is_synthetic"] is True
        assert len(data["objects"]) > 0

    def test_cli_sim_inject_noise(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "sim", "inject-noise", "--depth", "3.5", "--drop-rate", "0.05", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["clean_depth_m"] == 3.5
        assert "noisy_depth_m" in data
        assert "depth_error_mm" in data

    def test_cli_sim_domain_gap_report(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "sim", "domain-gap-report", "--samples", "30", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["reality_principle_verified"] is True
        assert data["domain_gap_score"] >= 0.0

    def test_cli_sim_text_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "sim", "domain-gap-report", "--samples", "20"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Sim-To-Real Domain Gap Report" in captured.out
        assert "Reality Principle: VERIFIED" in captured.out
