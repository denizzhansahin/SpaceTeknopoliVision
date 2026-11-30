"""Phase 21 test suite: Performance, Resource Budgets and Heterogeneous Scheduler.

Tests:
1. Schema & Data Structures: StagePriority, OverloadState, ExecutionBackend, TieredMemoryBudget, ResourceProfile, SchedulerPlan.
2. Stage Profiler & Latency Budget Tracker: StageProfiler context manager, LatencyBudgetTracker e2e sum, HardwareCapabilitiesProbe.
3. Tiered Memory Manager: Pinned keyframe protection, utility-ranked cache eviction, max RAM budget enforcement.
4. Dynamic QoS Controller: Invariant enforcement (P0 Critical Pose never dropped), bounded queue backpressure, graceful degradation state machine.
5. Heterogeneous Scheduler & CPU Fallback: J(o,b) cost evaluation, transfer overhead penalty, CpuFallbackHandler telemetry.
6. CLI Parity: `stv session perf profile`, `budget-check`, `schedule-plan`.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from spaceteknopolivision.spatial.scheduling import (
    CpuFallbackHandler,
    DynamicQoSController,
    ExecutionBackend,
    HardwareCapabilitiesProbe,
    HeterogeneousScheduler,
    LatencyBudgetTracker,
    MemoryBlock,
    OverloadState,
    ResourceProfile,
    SchedulerPlan,
    StagePriority,
    StageProfiler,
    StageTelemetry,
    TieredMemoryBudget,
    TieredMemoryManager,
)
from spaceteknopolivision.cli import main


class TestSchedulingSchema:
    def test_schema_defaults_and_serialization(self) -> None:
        telem = StageTelemetry(
            stage_name="perception",
            priority=StagePriority.HIGH_P1,
            backend=ExecutionBackend.APPLE_METAL,
            latency_ms=12.45,
            queue_wait_ms=1.2,
            transfer_overhead_ms=0.5,
            memory_rss_bytes=1024 * 1024 * 40,
            dropped=False,
            fallback_active=False,
            quality_score=0.98,
        )
        assert telem.stage_name == "perception"
        assert telem.priority == StagePriority.HIGH_P1
        t_dict = telem.to_dict()
        assert t_dict["stage_name"] == "perception"
        assert t_dict["backend"] == "APPLE_METAL"
        assert t_dict["latency_ms"] == 12.45

        budget = TieredMemoryBudget(
            max_ram_bytes=1000,
            current_ram_bytes=400,
            pinned_keyframe_count=2,
            active_block_count=3,
        )
        b_dict = budget.to_dict()
        assert b_dict["ram_utilization_pct"] == 40.0
        assert b_dict["pinned_keyframe_count"] == 2

        profile = ResourceProfile(profile_name="robotics_rgbd", target_fps=30.0)
        p_dict = profile.to_dict()
        assert p_dict["profile_name"] == "robotics_rgbd"
        assert p_dict["nominal_latency_budget_ms"] == 33.33


class TestProfilingAndLatencyTracker:
    def test_stage_profiler_context_manager(self) -> None:
        with StageProfiler("pose_slam", StagePriority.CRITICAL_P0, ExecutionBackend.CPU_SIMD) as prof:
            # Short busy-wait simulation
            total = sum(i * 2 for i in range(1000))
            assert total > 0

        assert prof.telemetry is not None
        assert prof.telemetry.stage_name == "pose_slam"
        assert prof.telemetry.latency_ms > 0.0
        assert prof.telemetry.dropped is False

    def test_latency_budget_tracker(self) -> None:
        tracker = LatencyBudgetTracker(target_budget_ms=33.33)
        tracker.record_stage("capture", 3.0)
        tracker.record_stage("preprocess", 2.0)
        tracker.record_stage("perception", 10.0)
        tracker.record_stage("pose", 5.0)
        tracker.record_stage("map", 4.0)

        assert tracker.total_e2e_latency_ms() == 24.0
        assert tracker.is_sla_breached() is False

        # Add heavy render that breaches SLA (24 + 15 = 39 > 33.33)
        tracker.record_stage("render", 15.0)
        assert tracker.total_e2e_latency_ms() == 39.0
        assert tracker.is_sla_breached() is True

        summary = tracker.get_summary()
        assert summary["sla_breached"] is True
        assert summary["total_e2e_latency_ms"] == 39.0

    def test_hardware_capabilities_probe(self) -> None:
        hw = HardwareCapabilitiesProbe.probe_system()
        assert "os" in hw
        assert "cpu_cores" in hw
        assert hw["cpu_cores"] > 0
        assert hw["recommended_backend"] in [e.value for e in ExecutionBackend]


class TestTieredMemoryManager:
    def test_allocation_and_eviction(self) -> None:
        budget = TieredMemoryBudget(max_ram_bytes=1000)
        mgr = TieredMemoryManager(budget)

        # 1. Allocate block within budget
        ok1 = mgr.allocate("block_a", size_bytes=400, utility_score=0.9, pin=True)
        ok2 = mgr.allocate("block_b", size_bytes=300, utility_score=0.3, pin=False)
        assert ok1 is True
        assert ok2 is True
        assert mgr.budget.current_ram_bytes == 700

        # 2. Allocate block that forces eviction of lowest-utility unpinned block
        # block_b (utility 0.3) must be evicted instead of block_a (pinned)
        ok3 = mgr.allocate("block_c", size_bytes=400, utility_score=0.7, pin=False)
        assert ok3 is True
        # 700 - 300 (block_b evicted) + 400 = 800
        assert mgr.budget.current_ram_bytes == 800
        assert "block_b" not in mgr.blocks
        assert "block_a" in mgr.blocks
        assert "block_c" in mgr.blocks

    def test_pinned_keyframe_protection(self) -> None:
        budget = TieredMemoryBudget(max_ram_bytes=600)
        mgr = TieredMemoryManager(budget)

        mgr.allocate("pinned_kf_1", size_bytes=300, utility_score=0.1, pin=True)
        mgr.allocate("pinned_kf_2", size_bytes=300, utility_score=0.1, pin=True)
        assert mgr.budget.current_ram_bytes == 600

        # Attempt to allocate more: since ALL existing blocks are pinned, eviction must fail
        ok = mgr.allocate("new_block", size_bytes=100, utility_score=0.9, pin=False)
        assert ok is False  # Cannot evict pinned keyframes!
        assert mgr.budget.current_ram_bytes == 600

        # Unpin one keyframe
        assert mgr.unpin_keyframe("pinned_kf_1") is True
        # Now new_block allocation succeeds because pinned_kf_1 is unpinned and evictable
        ok_retry = mgr.allocate("new_block", size_bytes=100, utility_score=0.9, pin=False)
        assert ok_retry is True


class TestDynamicQoSController:
    def test_overload_state_transitions(self) -> None:
        qos = DynamicQoSController(nominal_latency_ms=30.0, throttled_latency_ms=50.0, degraded_latency_ms=80.0)

        assert qos.evaluate_state(25.0) == OverloadState.NOMINAL
        assert qos.evaluate_state(45.0) == OverloadState.THROTTLED
        assert qos.evaluate_state(65.0) == OverloadState.DEGRADED
        assert qos.evaluate_state(95.0) == OverloadState.CRITICAL

    def test_priority_drop_invariants(self) -> None:
        qos = DynamicQoSController()

        # Invariant 1: P0 Critical Pose is NEVER dropped under any state or queue depth
        qos.evaluate_state(120.0)  # CRITICAL
        assert qos.should_drop(StagePriority.CRITICAL_P0, current_queue_len=0) is False
        assert qos.should_drop(StagePriority.CRITICAL_P0, current_queue_len=20, max_queue=16) is False

        # Invariant 2: Bounded queue backpressure
        assert qos.should_drop(StagePriority.HIGH_P1, current_queue_len=16, max_queue=16) is True

        # Invariant 3: Under CRITICAL, preview (P2) and async indexing (P3) are dropped
        assert qos.should_drop(StagePriority.MEDIUM_P2, current_queue_len=2) is True
        assert qos.should_drop(StagePriority.LOW_ASYNC_P3, current_queue_len=1) is True


class TestHeterogeneousSchedulerAndFallback:
    def test_cost_function_and_transfer_penalty(self) -> None:
        scheduler = HeterogeneousScheduler()

        # CPU compute: nominal 5 ms, 0 transfer
        cost_cpu = scheduler.compute_cost("det", ExecutionBackend.CPU_SIMD, nominal_cpu_ms=5.0, nominal_accel_ms=2.0, input_bytes=50_000)
        # Accel compute: nominal 2 ms + small transfer overhead
        cost_accel = scheduler.compute_cost("det", ExecutionBackend.APPLE_METAL, nominal_cpu_ms=5.0, nominal_accel_ms=2.0, input_bytes=50_000)

        assert cost_accel < cost_cpu  # Accelerator faster for small/medium tensor

        # Massive input transfer penalty: 200 MB transfer overhead makes CPU preferred
        cost_heavy_accel = scheduler.compute_cost("det", ExecutionBackend.APPLE_METAL, nominal_cpu_ms=5.0, nominal_accel_ms=2.0, input_bytes=200_000_000)
        assert cost_heavy_accel > cost_cpu

    def test_cpu_fallback_handler(self) -> None:
        handler = CpuFallbackHandler()
        event = handler.trigger_fallback(
            stage_name="superpoint_extractor",
            reason="CUDA Out of Memory (OOM)",
            quality_delta=0.02,
            latency_delta_ms=8.5,
        )
        assert event["fallback_backend"] == ExecutionBackend.FALLBACK_CPU.value
        assert event["reason"] == "CUDA Out of Memory (OOM)"
        assert len(handler.fallback_events) == 1

    def test_plan_generation(self) -> None:
        scheduler = HeterogeneousScheduler(ResourceProfile(profile_name="desktop_gpu", primary_backend=ExecutionBackend.APPLE_METAL))
        plan = scheduler.generate_plan(current_latency_ms=22.0)

        assert isinstance(plan, SchedulerPlan)
        assert plan.overload_state == OverloadState.NOMINAL
        assert "pose" in plan.stage_allocations
        assert plan.drop_decisions["pose"] is False


class TestPerformanceCliCommands:
    def test_cli_perf_profile(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "perf", "profile", "--profile", "robotics_rgbd", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["profile"]["profile_name"] == "robotics_rgbd"
        assert "hardware" in data
        assert "latency_budget" in data

    def test_cli_perf_budget_check(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "perf", "budget-check", "--max-ram-mb", "256", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["budget"]["max_ram_bytes"] == 256 * 1024 * 1024
        assert data["budget"]["pinned_keyframe_count"] == 2

    def test_cli_perf_schedule_plan(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "perf", "schedule-plan", "--profile", "edge_cpu", "--sim-load", "critical", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["overload_state"] == "CRITICAL"
        assert data["drop_decisions"]["render"] is True
        assert data["drop_decisions"]["pose"] is False  # P0 is protected

    def test_cli_perf_text_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["session", "perf", "profile", "--profile", "dev_cpu"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Resource Profile & Hardware Telemetry" in captured.out
        assert "SLA Status" in captured.out
