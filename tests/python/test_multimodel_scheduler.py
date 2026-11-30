"""
Tests for Multi-Model Execution, Graph Cost Model, and Memory Planning (FAZ 15).

Covers:
  - 15.1: Memory categories & budget enforcement (Persistent, Session, Scratch)
  - 15.2: Graph liveness analysis & buffer reuse efficiency
  - 15.3: Empirical node latency & memory profile store
  - 15.4: Deadline admission controller & critical path estimation
  - 15.5: Async priority execution queue & cooperative cancellation
  - 15.6: Dynamic micro-batching scheduler
  - 15.7: Safe operator fusion with mathematical reference parity & dead consumer protection
  - 15.8: Multi-device placement & copy bridge minimization
  - 15.9: Backpressure telemetry & queue drop policies
  - 15.10: Scheduler stress testing & starvation prevention
"""

import time
import tempfile
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.scheduler.memory_categories import (
    MemoryCategory,
    MemoryBlock,
    ResourceExhaustionError,
    MemoryCategoryTracker,
)
from spaceteknopolivision.scheduler.liveness import (
    GraphLivenessAnalyzer,
    LivenessAnalysisReport,
)
from spaceteknopolivision.scheduler.profile_store import (
    NodeExecutionProfile,
    NodeProfileStore,
)
from spaceteknopolivision.scheduler.admission import (
    AdmissionDecision,
    DeadlineAdmissionController,
)
from spaceteknopolivision.scheduler.async_queue import (
    ExecutionFuture,
    AsyncExecutionQueue,
)
from spaceteknopolivision.scheduler.cancellation_backpressure import (
    CancelledError,
    CancellationTokenSource,
)
from spaceteknopolivision.scheduler.batching import (
    DynamicBatchingScheduler,
)
from spaceteknopolivision.scheduler.operator_fusion import (
    FusionParityReport,
    LinearActivationFusionRule,
    OperatorFusionEngine,
)
from spaceteknopolivision.scheduler.graph_fusion_rules import (
    GraphNode,
    SimpleGraph,
    ConvBNReluFusionRule,
    ResizeNormalizeFusionRule,
)
from spaceteknopolivision.scheduler.device_placement import (
    TransferNode,
    DevicePlacementPlan,
    DevicePlacementPlanner,
)
from spaceteknopolivision.scheduler.backpressure_metrics import (
    DropPolicy,
    QueueMetricsSnapshot,
    EnhancedBackpressureController,
)
from spaceteknopolivision.scheduler.stress_testing import (
    StressTestReport,
    AgingPriorityScheduler,
    SchedulerStressTester,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_memory_categories_and_budget_tracking():
    """15.1: Verifies allocation, deallocation, and budget ceilings across Persistent, Session, and Scratch memory."""
    tracker = MemoryCategoryTracker(
        persistent_budget_bytes=16 * 1024 * 1024,
        session_budget_bytes=8 * 1024 * 1024,
        scratch_budget_bytes=16 * 1024 * 1024,
    )

    # Allocate persistent model weights (10 MB)
    b_weights = tracker.allocate(
        category=MemoryCategory.PERSISTENT,
        block_id="weights_backbone",
        size_bytes=10 * 1024 * 1024,
    )
    assert b_weights.category == MemoryCategory.PERSISTENT
    bd = tracker.get_breakdown()
    assert bd["current"]["persistent_bytes"] == 10 * 1024 * 1024

    # Allocate session queue / cache (4 MB)
    b_session = tracker.allocate(
        category=MemoryCategory.SESSION,
        block_id="temporal_queue",
        size_bytes=4 * 1024 * 1024,
    )
    assert b_session.category == MemoryCategory.SESSION
    bd = tracker.get_breakdown()
    assert bd["current"]["session_bytes"] == 4 * 1024 * 1024

    # Allocate scratch intermediate activations (8 MB)
    b_scratch = tracker.allocate(
        category=MemoryCategory.SCRATCH,
        block_id="act_fmap_1",
        size_bytes=8 * 1024 * 1024,
    )
    assert b_scratch.category == MemoryCategory.SCRATCH
    bd = tracker.get_breakdown()
    assert bd["current"]["scratch_bytes"] == 8 * 1024 * 1024
    assert bd["current"]["total_bytes"] == 22 * 1024 * 1024
    assert bd["peak"]["total_peak_bytes"] == 22 * 1024 * 1024

    # Deallocate scratch intermediate activations
    assert tracker.release("act_fmap_1") is True
    bd = tracker.get_breakdown()
    assert bd["current"]["scratch_bytes"] == 0
    assert bd["current"]["total_bytes"] == 14 * 1024 * 1024
    assert bd["peak"]["total_peak_bytes"] == 22 * 1024 * 1024

    # Test ResourceExhaustionError on exceeding category budget
    with pytest.raises(ResourceExhaustionError) as exc_info:
        tracker.allocate(
            category=MemoryCategory.PERSISTENT,
            block_id="huge_weights",
            size_bytes=12 * 1024 * 1024,
        )
    assert "persistent" in str(exc_info.value).lower()

    # Release by category
    released_count = tracker.release_category(MemoryCategory.SCRATCH)
    assert released_count == 0


def test_graph_liveness_analyzer_and_reuse():
    """15.2: Verifies tensor liveness interval extraction, lower bound estimation, and arena reuse efficiency."""
    analyzer = GraphLivenessAnalyzer(default_alignment=64)

    # Linear pipeline: in -> n0 -> b0 -> n1 -> b1 -> n2 -> b2 -> n3 -> b3 -> n4 -> out
    nodes = [
        GraphNode(id="n0", op_type="resize", inputs=["raw_in"], outputs=["b0"]),
        GraphNode(id="n1", op_type="normalize", inputs=["b0"], outputs=["b1"]),
        GraphNode(id="n2", op_type="conv2d", inputs=["b1"], outputs=["b2"]),
        GraphNode(id="n3", op_type="batch_norm", inputs=["b2"], outputs=["b3"]),
        GraphNode(id="n4", op_type="relu", inputs=["b3"], outputs=["out"]),
    ]

    buffer_sizes = {
        "b0": 4 * 1024 * 1024,
        "b1": 4 * 1024 * 1024,
        "b2": 4 * 1024 * 1024,
        "b3": 4 * 1024 * 1024,
        "out": 1 * 1024 * 1024,
    }

    report = analyzer.analyze(
        nodes=nodes,
        buffer_sizes=buffer_sizes,
        graph_inputs=["raw_in"],
        graph_outputs=["out"],
    )

    assert report.num_buffers == 5
    assert report.unshared_sum_bytes == 17 * 1024 * 1024
    assert report.theoretical_lower_bound_bytes < report.unshared_sum_bytes
    assert report.arena_allocated_bytes <= 8 * 1024 * 1024 + 1024
    assert report.reuse_efficiency >= 0.40
    assert report.allocation_plan.valid

    d = report.to_dict()
    assert d["reuse_efficiency_pct"] >= 40.0
    assert d["is_plan_valid"] is True


def test_node_profile_store_quantiles():
    """15.3: Verifies empirical percentile tracking (p50/p95/p99), scratch bytes, and profile persistence."""
    store = NodeProfileStore()

    # Record 30 synthetic latency samples for a custom operator
    for i in range(1, 31):
        store.record_execution(
            op_type="custom_transformer_layer",
            device="cpu",
            latency_ms=float(i),
            scratch_bytes=512 * 1024,
            flops=1e7,
            memory_bytes=512 * 1024,
        )

    prof = store.get_profile("custom_transformer_layer", "cpu")
    assert prof.sample_count == 30
    assert 14.0 <= prof.p50_latency_ms <= 17.0
    assert prof.p95_latency_ms >= 27.0
    assert prof.peak_scratch_bytes == 512 * 1024
    assert prof.arithmetic_intensity > 0.0

    # Test critical path estimation
    nodes = [
        GraphNode(id="n0", op_type="resize", inputs=["in"], outputs=["b0"]),
        GraphNode(id="n1", op_type="conv2d", inputs=["b0"], outputs=["b1"]),
        GraphNode(id="n2", op_type="nms", inputs=["b1"], outputs=["out"]),
    ]
    crit_path = store.estimate_critical_path(nodes=nodes, quantile="p50")
    assert crit_path > 0.0
    # resize (0.45) + conv2d (2.50) + nms (0.80) = ~3.75 ms
    assert 3.0 <= crit_path <= 5.0

    # Serialization and loading
    with tempfile.TemporaryDirectory() as tmpdir:
        save_file = Path(tmpdir) / "profile_store.json"
        store.save(save_file)
        assert save_file.exists()

        restored_store = NodeProfileStore.load(save_file)
        restored_prof = restored_store.get_profile("custom_transformer_layer", "cpu")
        assert restored_prof.sample_count == 30
        assert restored_prof.p50_latency_ms == prof.p50_latency_ms


def test_deadline_admission_controller():
    """15.4: Verifies deadline admission evaluation and fail-fast rejection for doomed tasks."""
    store = NodeProfileStore()
    controller = DeadlineAdmissionController(profile_store=store, safety_factor=1.15, quantile="p95")

    nodes = [
        GraphNode(id="n0", op_type="conv2d", inputs=["in"], outputs=["b0"]),
        GraphNode(id="n1", op_type="conv2d", inputs=["b0"], outputs=["out"]),
    ]

    # Generous deadline (30 ms) -> ADMITTED
    decision_pass = controller.evaluate(nodes=nodes, deadline_ms=30.0, queue_pending_ms=0.0)
    assert decision_pass.admitted is True
    assert decision_pass.reason == "ADMITTED"
    assert controller.total_admitted == 1

    # Impossible deadline (4.0 ms) -> DEADLINE_CANNOT_BE_MET
    decision_fail = controller.evaluate(nodes=nodes, deadline_ms=4.0, queue_pending_ms=0.0)
    assert decision_fail.admitted is False
    assert decision_fail.reason == "DEADLINE_CANNOT_BE_MET"
    assert controller.total_rejected == 1
    assert controller.saved_compute_ms > 0.0


def test_async_execution_queue_and_cancellation():
    """15.5: Verifies priority-ordered async execution and cooperative cancellation via tokens."""
    queue = AsyncExecutionQueue(num_workers=2, max_queue_size=50)

    # 1. Successful priority task execution
    def multiply_op(a, b):
        return a * b

    f1 = queue.submit(multiply_op, 6, 7, priority=5)
    assert f1.result(timeout=3.0) == 42
    assert f1.done() is True
    assert f1.cancelled() is False

    # 2. Cooperative cancellation before execution
    cts = CancellationTokenSource()
    token = cts.token
    cts.cancel("Cancelled before worker pickup")

    f_cancelled = queue.submit(multiply_op, 10, 10, token=token)
    with pytest.raises(CancelledError):
        f_cancelled.result(timeout=3.0)

    assert f_cancelled.cancelled() is True
    assert f_cancelled.done() is True

    queue.shutdown(wait=True)


def test_dynamic_batching_scheduler():
    """15.6: Verifies micro-batching accumulation, timeout dispatch, and future resolution."""
    invocations = []

    def batch_kernel(stacked_tensors):
        invocations.append(len(stacked_tensors))
        return [stacked_tensors[i] * 2 for i in range(len(stacked_tensors))]

    batcher = DynamicBatchingScheduler(
        batch_infer_fn=batch_kernel,
        max_batch_size=4,
        max_wait_ms=50.0,
    )

    f1 = batcher.submit(np.array([2, 3], dtype=np.int32))
    f2 = batcher.submit(np.array([4, 5], dtype=np.int32))
    f3 = batcher.submit(np.array([6, 7], dtype=np.int32))

    res1 = f1.result(timeout=3.0)
    res2 = f2.result(timeout=3.0)
    res3 = f3.result(timeout=3.0)

    assert np.array_equal(res1, np.array([4, 6], dtype=np.int32))
    assert np.array_equal(res2, np.array([8, 10], dtype=np.int32))
    assert np.array_equal(res3, np.array([12, 14], dtype=np.int32))
    assert len(invocations) >= 1

    batcher.shutdown()


def test_operator_fusion_parity_and_dead_consumers():
    """15.7: Verifies Conv+BN+ReLU mathematical parity (error <= 1e-5) and dead consumer protection."""
    engine = OperatorFusionEngine(tolerance=1e-5)

    # 1. Parity audit between fused and unfused paths
    parity = engine.verify_conv_bn_relu_parity(input_shape=(2, 4, 8, 8), seed=123)
    assert parity.is_parity_verified is True
    assert parity.max_absolute_error <= 1e-5
    assert parity.fused_shape == parity.unfused_shape

    # 2. Dead consumer guard: intermediate output consumed elsewhere cannot be fused
    graph_branch = SimpleGraph(graph_inputs=["x"], graph_outputs=["out_main", "out_branch"])
    graph_branch.add_node(GraphNode(id="n_conv", op_type="conv2d", inputs=["x"], outputs=["conv_out"]))
    graph_branch.add_node(GraphNode(id="n_bn", op_type="batch_norm", inputs=["conv_out"], outputs=["out_main"]))
    graph_branch.add_node(GraphNode(id="n_side", op_type="relu", inputs=["conv_out"], outputs=["out_branch"]))

    fused_graph, fusions_count = engine.optimize_graph(graph_branch)
    assert "n_conv" in fused_graph.nodes
    assert "n_side" in fused_graph.nodes

    # 3. Safe linear sequence fusions
    graph_linear = SimpleGraph(graph_inputs=["x"], graph_outputs=["out"])
    graph_linear.add_node(GraphNode(id="n_resize", op_type="resize", inputs=["x"], outputs=["resized"]))
    graph_linear.add_node(GraphNode(id="n_norm", op_type="normalize", inputs=["resized"], outputs=["out"]))

    fused_linear, count = engine.optimize_graph(graph_linear)
    assert count == 1
    assert len(fused_linear.nodes) == 1


def test_device_placement_planner_copy_minimization():
    """15.8: Verifies heterogeneous device placement and minimal cross-device copy bridge insertion."""
    planner = DevicePlacementPlanner()

    nodes = [
        GraphNode(id="n0", op_type="resize", inputs=["in"], outputs=["b0"], params={"flops": 1e6}),
        GraphNode(id="n1", op_type="conv2d", inputs=["b0"], outputs=["b1"], params={"flops": 1e8}),
        GraphNode(id="n2", op_type="relu", inputs=["b1"], outputs=["out"], params={"flops": 1e5}),
    ]

    # Homogeneous CPU placement
    plan_cpu = planner.plan_placement(nodes=nodes, available_devices=["cpu"])
    assert len(plan_cpu.transfer_nodes) == 0
    assert plan_cpu.node_placements["n0"] == "cpu"
    assert plan_cpu.node_placements["n1"] == "cpu"

    # Multi-device placement evaluation
    plan_multi = planner.plan_placement(nodes=nodes, available_devices=["cpu", "cuda"])
    assert isinstance(plan_multi, DevicePlacementPlan)
    assert len(plan_multi.node_placements) == 3


def test_enhanced_backpressure_and_drop_policies():
    """15.9: Verifies queue metrics calculation and drop policies (LOSSLESS, DROP_OLDEST, REJECT_NEW)."""
    # 1. DROP_OLDEST policy
    ctrl_oldest = EnhancedBackpressureController(max_queue_size=3, drop_policy=DropPolicy.DROP_OLDEST)
    assert ctrl_oldest.enqueue(1) is True
    assert ctrl_oldest.enqueue(2) is True
    assert ctrl_oldest.enqueue(3) is True
    # 4th item forces drop of 1st item
    assert ctrl_oldest.enqueue(4) is True
    assert ctrl_oldest.total_dropped == 1
    assert ctrl_oldest.size == 3
    items = [ctrl_oldest.dequeue() for _ in range(3)]
    assert items == [2, 3, 4]

    # 2. REJECT_NEW policy
    ctrl_reject = EnhancedBackpressureController(max_queue_size=2, drop_policy=DropPolicy.REJECT_NEW)
    assert ctrl_reject.enqueue(10) is True
    assert ctrl_reject.enqueue(20) is True
    # 3rd item is rejected
    assert ctrl_reject.enqueue(30) is False
    assert ctrl_reject.total_rejected == 1
    assert ctrl_reject.size == 2

    # 3. Telemetry snapshot
    metrics = ctrl_oldest.get_metrics()
    assert metrics.current_depth == 0
    assert metrics.drop_count == 1
    assert metrics.utilization_ratio == 0.0


def test_scheduler_stress_testing_and_aging():
    """15.10: Verifies starvation prevention via priority aging and zero deadlock under stress."""
    # 1. Aging priority scheduler
    aging_sched = AgingPriorityScheduler(age_interval_s=0.01)
    aging_sched.add_task("low_prio", base_priority=1, fn=lambda: 1)
    aging_sched.add_task("high_prio", base_priority=100, fn=lambda: 2)
    assert aging_sched.size() == 2

    # 2. Scheduler stress tester
    tester = SchedulerStressTester(starvation_threshold_ms=500.0)
    report = tester.run_stress_test(
        num_tasks=20,
        num_producers=2,
        num_workers=2,
    )

    assert report.total_submitted == 20
    assert report.total_completed == 20
    assert report.total_deadlocks == 0
    assert report.is_zero_starvation is True
    assert report.p95_wait_time_ms >= 0.0

    d = report.to_dict()
    assert d["total_completed"] == 20
    assert d["is_zero_starvation"] is True
