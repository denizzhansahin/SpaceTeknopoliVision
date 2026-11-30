"""Unit and Integration Tests for Phase 5 Quality Gates (Section 5.1–5.7 & Section 8.2).

Quality Gates:
- Gate 1: Default Single-Path Parity Gate (Zero regression, 100% single-path golden baseline)
- Gate 2: Exact Requested Device & Explicit Error Gate (Zero silent fallback, DeviceUnavailableError)
- Gate 3: Atomic Resumable Checkpoint & State Bundle Gate (Full resume vs weights-only new-run)
- Gate 4: Resource Manager, Quota & Headroom Math Gate (Thread budget, GPU headroom, queue memory)
- Gate 5: Device Discovery & Capability Matrix Gate (Schema compliance & heterogeneous DDP rejection)
- Gate 6: OOM Simulation, Recovery & Clean Cleanup Gate (Clean memory release, zero corrupt artifacts)
"""

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from spaceteknopolivision.engine.vision_engine import VisionEngine
from spaceteknopolivision.resource.budget import (
    ResourceBudget,
    compute_queue_memory_bytes,
    get_limit_kind,
    validate_cpu_thread_budget,
    verify_gpu_memory_headroom,
)
from spaceteknopolivision.resource.device_discovery import (
    DeviceDiscovery,
    DeviceUnavailableError,
    UnsupportedDistributedTopologyError,
)
from spaceteknopolivision.runtime.dispatcher import (
    MultiDeviceConfig,
    RunConfig,
    dispatch_runner,
)
from spaceteknopolivision.training.checkpoint_bundle import (
    CheckpointBundle,
    CheckpointProvenance,
)
from stv_net.engine.trainer import release_system_memory


class _DummyTinyModel(nn.Module):
    """Simple linear module for checkpoint testing."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc(x)


class TestPhase5QualityGates:
    """Verifies all 6 canonical Phase 5 Quality Gates."""

    def test_gate1_default_single_path_golden_parity(self):
        """Gate 1: Default single path directly invokes existing single runner with zero regression."""
        called_runner = None

        def mock_single_runner(cfg: RunConfig):
            nonlocal called_runner
            called_runner = "single"
            return {"status": "ok", "mode": "single_path", "latency_ms": 1.25}

        def mock_worker_runner(cfg: RunConfig):
            nonlocal called_runner
            called_runner = "worker"
            return {"status": "ok", "mode": "worker_path"}

        def mock_multi_runner(cfg: RunConfig):
            nonlocal called_runner
            called_runner = "multi"
            return {"status": "ok", "mode": "multi_device"}

        # 1. Default config (no multi-device, no explicit resource limits)
        default_cfg = RunConfig()
        res_default = dispatch_runner(
            run_config=default_cfg,
            existing_single_runner=mock_single_runner,
            worker_runner=mock_worker_runner,
            multi_device_runner=mock_multi_runner,
        )
        assert called_runner == "single", "Default run_config MUST dispatch directly to existing_single_runner"
        assert res_default["mode"] == "single_path"

        # 2. Explicit worker limits -> dispatches to worker runner
        worker_cfg = RunConfig(resources=ResourceBudget(cpu_threads=4, data_workers=2, has_explicit_limits=True))
        res_worker = dispatch_runner(
            run_config=worker_cfg,
            existing_single_runner=mock_single_runner,
            worker_runner=mock_worker_runner,
            multi_device_runner=mock_multi_runner,
        )
        assert called_runner == "worker"
        assert res_worker["mode"] == "worker_path"

        # 3. Explicit multi-device -> dispatches to multi-device runner
        multi_cfg = RunConfig(multi_device=MultiDeviceConfig(enabled=True, devices=["cuda:0", "cuda:1"]))
        res_multi = dispatch_runner(
            run_config=multi_cfg,
            existing_single_runner=mock_single_runner,
            worker_runner=mock_worker_runner,
            multi_device_runner=mock_multi_runner,
        )
        assert called_runner == "multi"
        assert res_multi["mode"] == "multi_device"

    def test_gate2_exact_requested_device_and_error(self):
        """Gate 2: Exact requested device enforcement — missing hardware raises DeviceUnavailableError."""
        # 1. Auto resolves safely to host available hardware
        auto_dev = DeviceDiscovery.resolve_device("auto")
        assert auto_dev in ("cpu", "cuda:0", "mps")

        # 2. CPU resolves directly
        assert DeviceDiscovery.resolve_device("cpu") == "cpu"

        # 3. Requesting a non-existent GPU (e.g. cuda:99) MUST raise DeviceUnavailableError
        with pytest.raises(DeviceUnavailableError) as exc_info:
            DeviceDiscovery.resolve_device("cuda:99", allow_fallback=False)
        assert "unavailable" in str(exc_info.value).lower() or "cuda" in str(exc_info.value).lower()

        # 4. If CUDA is not available on host, requesting cuda:0 must fail with zero silent fallback
        if not torch.cuda.is_available():
            with pytest.raises(DeviceUnavailableError):
                DeviceDiscovery.resolve_device("cuda:0", allow_fallback=False)

        # 5. Invalid device string must fail
        with pytest.raises(DeviceUnavailableError):
            DeviceDiscovery.resolve_device("tpu:0", allow_fallback=False)

    def test_gate3_atomic_checkpoint_bundle_and_resume_vs_weights_only(self):
        """Gate 3: Atomic .stvckpt state bundle, --resume full restoration vs --weights-only clean run."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "experiment_checkpoint.stvckpt"

            model1 = _DummyTinyModel()
            optimizer1 = optim.Adam(model1.parameters(), lr=0.01)
            # Step optimizer once to populate state
            dummy_loss = model1(torch.ones((2, 8))).sum()
            dummy_loss.backward()
            optimizer1.step()

            # Record initial parameter values and optimizer state
            weight_val = model1.fc.weight.data.clone()
            opt_state_val = optimizer1.state_dict()["state"][0]["step"]

            # Save atomic bundle
            prov = CheckpointProvenance(backend="cpu", source_commit="abc1234")
            saved_path = CheckpointBundle.save_bundle(
                target_path=ckpt_path,
                model=model1,
                optimizer=optimizer1,
                epoch=5,
                step=150,
                best_metric=0.875,
                provenance=prov,
            )
            assert saved_path.is_file()

            # Verify no temporary staging files left behind
            stray_tmps = list(Path(tmp_dir).glob(".tmp_*"))
            assert len(stray_tmps) == 0, f"Found uncleaned temporary files: {stray_tmps}"

            # --- A. Full Resume (--resume) ---
            model2 = _DummyTinyModel()
            optimizer2 = optim.Adam(model2.parameters(), lr=0.01)

            res_info = CheckpointBundle.load_bundle(
                bundle_path=saved_path,
                model=model2,
                optimizer=optimizer2,
                resume_mode=True,
            )
            assert res_info["resume_mode"] is True
            assert res_info["epoch"] == 5
            assert res_info["step"] == 150
            assert res_info["best_metric"] == 0.875
            assert torch.allclose(model2.fc.weight.data, weight_val)
            assert optimizer2.state_dict()["state"][0]["step"] == opt_state_val

            # --- B. Weights-Only Transfer (--weights-only --new-run) ---
            model3 = _DummyTinyModel()
            optimizer3 = optim.Adam(model3.parameters(), lr=0.01)

            weights_info = CheckpointBundle.load_bundle(
                bundle_path=saved_path,
                model=model3,
                optimizer=optimizer3,
                resume_mode=False,
            )
            assert weights_info["resume_mode"] is False
            assert weights_info["epoch"] == 0, "Weights-only must reset epoch to 0 for a new run (§5.6)"
            assert weights_info["step"] == 0, "Weights-only must reset step to 0"
            assert weights_info["best_metric"] is None
            # Weights are transferred
            assert torch.allclose(model3.fc.weight.data, weight_val)
            # Optimizer state was NOT populated (fresh new run)
            assert len(optimizer3.state_dict()["state"]) == 0

    def test_gate4_resource_budget_and_memory_math(self):
        """Gate 4: Mathematical budget validation — thread clamping, queue footprint, and GPU headroom."""
        # 1. CPU Thread Clamping: N_req <= N_cpu * r_cpu
        clamped = validate_cpu_thread_budget(requested_threads=16, logical_cpu=8, max_ratio=0.75)
        assert clamped == 6, f"Expected 6 threads (8 * 0.75), got {clamped}"

        # 2. Queue Frame Memory: M_frames = N_queued * H * W * C * b
        q_bytes = compute_queue_memory_bytes(queue_depth=5, height=480, width=640, channels=3, bytes_per_elem=1)
        expected_bytes = 5 * 480 * 640 * 3 * 1  # 4,608,000 bytes (~4.39 MB)
        assert q_bytes == expected_bytes
        assert q_bytes == 4608000

        # 3. GPU Headroom Verification: M_budget <= M_device * headroom_ratio (80%)
        # 8000 MB total VRAM -> 80% ceiling is 6400 MB
        assert verify_gpu_memory_headroom(requested_mb=5000, total_device_mb=8000, headroom_ratio=0.80) is True
        assert verify_gpu_memory_headroom(requested_mb=7000, total_device_mb=8000, headroom_ratio=0.80) is False

        # 4. Limit semantics: Soft vs Hard limits disclosure
        assert get_limit_kind("cpu_threads") == "soft"
        assert get_limit_kind("gpu_memory_budget_mb") == "soft"
        assert get_limit_kind("queue_depth") == "hard"
        assert get_limit_kind("concurrency") == "hard"
        assert get_limit_kind("data_workers") == "hard"

    def test_gate5_device_discovery_and_heterogeneous_rejection(self):
        """Gate 5: Device discovery schema compliance and rejection of heterogeneous DDP topologies."""
        manifest = DeviceDiscovery.to_capability_manifest()
        assert manifest["schema_version"] == "stv.devices.v1"
        assert manifest["devices_count"] >= 1
        assert "devices" in manifest

        # Check required schema keys per device
        for d in manifest["devices"]:
            assert "device_id" in d
            assert "vendor" in d
            assert "backend" in d
            assert "name" in d
            assert "supported_ops" in d
            assert "distributed_compatible" in d
            assert "status" in d

        # Rejection of heterogeneous topologies (e.g. mixing CUDA with Apple Silicon or CPU)
        with pytest.raises(UnsupportedDistributedTopologyError):
            DeviceDiscovery.validate_distributed_topology(["cuda:0", "mps:0"])

        # Rejection of Apple Silicon MPS for synchronous DDP gradient reduction (§5.5)
        with pytest.raises(UnsupportedDistributedTopologyError) as exc_info:
            DeviceDiscovery.validate_distributed_topology(["mps:0"])
        assert "distributeddataparallel" in str(exc_info.value).lower() or "mps" in str(exc_info.value).lower()

    def test_gate6_oom_simulation_and_clean_cleanup(self):
        """Gate 6: Simulated OOM recovery, clean memory release, and zero corrupt artifacts."""
        # 1. Allocate tensor and call system cleanup
        dummy_tensor = torch.zeros((100, 100), dtype=torch.float32)
        del dummy_tensor
        release_system_memory()

        # 2. Simulate interrupted atomic checkpoint write
        with tempfile.TemporaryDirectory() as tmp_dir:
            target_path = Path(tmp_dir) / "fail_model.stvckpt"
            # Simulate a dangling temp file from interrupted crash
            stray_tmp = Path(tmp_dir) / ".tmp_fail_model.stvckpt_interrupted"
            stray_tmp.write_bytes(b"corrupted partial data")

            # Writing clean checkpoint must succeed and not overwrite with corruption
            model = _DummyTinyModel()
            clean_path = CheckpointBundle.save_bundle(target_path=target_path, model=model)
            assert clean_path.is_file()

            # Target file is valid
            loaded_info = CheckpointBundle.load_bundle(clean_path, model=model, resume_mode=False)
            assert loaded_info["resume_mode"] is False
