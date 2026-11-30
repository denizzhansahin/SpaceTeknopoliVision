"""
SpaceTeknopoliVision (STV) - Phase 3 MVP Integration Tests.
Conforms to Planlama-21 Section 3, 6 (Faz 3) & 9.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.contracts.temporal_memory import (
    Box2D,
    EntityObservation,
    FrameContext,
    Point3D,
)
from spaceteknopolivision.memory import (
    MemoryConfig,
    MockTemporalReuseAdapter,
    TemporalMemoryCoordinator,
)
from spaceteknopolivision.sdk import PipelineConfig, STVEngine, STVPipeline

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_CKPT_CANDIDATES = [
    WORKSPACE_ROOT / "checkpoints" / "best_model.pt",
    WORKSPACE_ROOT.parent / "checkpoints" / "best_model.pt",
]
CHECKPOINT_PATH = str(next((p for p in _CKPT_CANDIDATES if p.is_file()), _CKPT_CANDIDATES[0]))


def test_cli_infer_memory_mode_off():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_p = os.path.join(tmpdir, "test_input.ppm")
        # Create minimal 64x64 PPM image
        with open(img_p, "wb") as f:
            f.write(b"P6\n64 64\n255\n" + b"\x80" * (64 * 64 * 3))

        cmd = [
            sys.executable,
            "spaceteknopolivision/cli.py",
            "infer",
            "--model", CHECKPOINT_PATH,
            "--source", img_p,
            "--memory-mode", "off",
            "--output", os.path.join(tmpdir, "out.ppm"),
        ]
        res = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"CLI command failed:\n{res.stderr}"
        assert "[Result] Detections found:" in res.stdout


def test_cli_infer_temporal_state_and_spatial():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_p = os.path.join(tmpdir, "test_input.ppm")
        with open(img_p, "wb") as f:
            f.write(b"P6\n64 64\n255\n" + b"\x80" * (64 * 64 * 3))

        cmd = [
            sys.executable,
            "spaceteknopolivision/cli.py",
            "infer",
            "--model", CHECKPOINT_PATH,
            "--source", img_p,
            "--temporal-state-cache",
            "--spatial-memory",
            "--output", os.path.join(tmpdir, "out.ppm"),
        ]
        res = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"CLI command failed:\n{res.stderr}"
        assert "[Result] Detections found:" in res.stdout


def test_cli_infer_tfc_warning_fallback():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_p = os.path.join(tmpdir, "test_input.ppm")
        with open(img_p, "wb") as f:
            f.write(b"P6\n64 64\n255\n" + b"\x80" * (64 * 64 * 3))

        cmd = [
            sys.executable,
            "spaceteknopolivision/cli.py",
            "infer",
            "--model", CHECKPOINT_PATH,
            "--source", img_p,
            "--temporal-feature-cache",
            "--output", os.path.join(tmpdir, "out.ppm"),
        ]
        res = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"CLI command failed:\n{res.stderr}"
        assert "[TFC Warning]" in res.stdout


def test_cli_telemetry_and_result_output():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_p = os.path.join(tmpdir, "test_input.ppm")
        with open(img_p, "wb") as f:
            f.write(b"P6\n64 64\n255\n" + b"\x80" * (64 * 64 * 3))

        tel_p = os.path.join(tmpdir, "telemetry.json")
        res_p = os.path.join(tmpdir, "results.jsonl")

        cmd = [
            sys.executable,
            "spaceteknopolivision/cli.py",
            "infer",
            "--model", CHECKPOINT_PATH,
            "--source", img_p,
            "--memory-telemetry", tel_p,
            "--result-output", res_p,
            "--output", os.path.join(tmpdir, "out.ppm"),
        ]
        res = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"CLI command failed:\n{res.stderr}"

        # Verify telemetry file
        assert os.path.isfile(tel_p)
        with open(tel_p, "r", encoding="utf-8") as f:
            tel_data = json.load(f)
        assert "stv_tfc_hit_total" in tel_data
        assert "stv_tsc_active_tracks" in tel_data

        # Verify results.jsonl file
        assert os.path.isfile(res_p)
        with open(res_p, "r", encoding="utf-8") as f:
            line = f.readline().strip()
        assert len(line) > 0


def test_end_to_end_ab_performance():
    engine = STVEngine()
    frame = np.zeros((640, 640, 3), dtype=np.uint8)

    # Mode A: Memory OFF
    cfg_a = PipelineConfig(
        tasks=["detect"],
        robotic_ai=False,
        memory_config=MemoryConfig(
            temporal_feature_cache=False,
            temporal_state_cache=False,
            spatial_entity_memory=False,
        ),
    )
    with STVPipeline(engine, cfg_a) as pipeline_a:
        for _ in range(10):
            res_a = pipeline_a.infer(frame)
        assert res_a is not None

    # Mode B: Memory ON
    cfg_b = PipelineConfig(
        tasks=["detect"],
        robotic_ai=False,
        memory_config=MemoryConfig(
            temporal_feature_cache=False,
            temporal_state_cache=True,
            spatial_entity_memory=True,
        ),
    )
    with STVPipeline(engine, cfg_b) as pipeline_b:
        for _ in range(10):
            res_b = pipeline_b.infer(frame)
        assert res_b is not None
        assert hasattr(res_b, "frame_context")
        assert res_b.frame_context.sequence == 10


def test_soak_1000_frames_stability():
    def _rss_mb() -> float:
        try:
            import resource
            u = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return u / (1024.0 * 1024.0) if sys.platform == "darwin" else u / 1024.0
        except ImportError:
            import psutil
            return psutil.Process().memory_info().rss / (1024.0 * 1024.0)

    cfg = MemoryConfig(
        temporal_feature_cache=False,
        temporal_state_cache=True,
        spatial_entity_memory=True,
        max_memory_mb=512,
    )
    coord = TemporalMemoryCoordinator(cfg)

    # Initial RSS
    init_mb = _rss_mb()

    class DummyRes:
        orig_img = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = []
        map_revision = 1

    r = DummyRes()
    for seq in range(1, 1001):
        ctx = FrameContext("stream_soak", "sess_01", seq, seq * 33_333_333, 640, 480, "m1", "p1")
        coord.process_frame(r, ctx)

    final_mb = _rss_mb()

    delta_mb = max(0.0, final_mb - init_mb)
    slope_per_frame = delta_mb / 1000.0

    assert delta_mb <= 50.0
    assert slope_per_frame <= 1e-2  # Leak slope under threshold
    tel = coord.telemetry_report()
    assert tel["stv_tsc_active_tracks"] <= 10
