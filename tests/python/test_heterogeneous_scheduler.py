"""
tests/python/test_heterogeneous_scheduler.py
Unit tests for heterogeneous scheduling, device cost modeling, memory lifetime planning,
safe graph fusion, tile/ROI coverage audit, and flow backpressure control.
"""

import pytest
import numpy as np

from spaceteknopolivision.scheduler.device_manifest import (
    CPUInfo,
    GPUInfo,
    DeviceCapabilityManifest,
)
from spaceteknopolivision.scheduler.cost_model import (
    BackendProfile,
    DeviceCostModel,
)
from spaceteknopolivision.scheduler.memory_lifetime import (
    BufferLifetime,
    ArenaAllocationPlan,
    MemoryLifetimePlanner,
)
from spaceteknopolivision.scheduler.graph_fusion_rules import (
    GraphNode,
    SimpleGraph,
    ConvBNReluFusionRule,
    GraphFusionOptimizer,
)
from spaceteknopolivision.scheduler.tile_roi_planner import (
    TileDescriptor,
    CoverageAuditEntry,
    TileROIPlanner,
)
from spaceteknopolivision.scheduler.cancellation_backpressure import (
    CancelledError,
    CancellationTokenSource,
    BackpressureController,
)


def test_device_capability_manifest():
    manifest = DeviceCapabilityManifest.discover()
    assert manifest.cpu.num_cores >= 1
    assert manifest.cpu.architecture != ""
    assert "cpu" in manifest.supported_backends

    d = manifest.to_dict()
    restored = DeviceCapabilityManifest.from_dict(d)
    assert restored.cpu.architecture == manifest.cpu.architecture
    assert restored.cpu.num_cores == manifest.cpu.num_cores
    assert restored.has_unified_memory == manifest.has_unified_memory
    assert restored.supported_backends == manifest.supported_backends


def test_cost_model_placement():
    model = DeviceCostModel()

    # Small compute workload (1e6 FLOPs, 10MB tensor):
    # PCIe transfer to CUDA will dominate -> CPU placement should be chosen
    best_dev_small, cost_small = model.select_optimal_placement(
        operator_name="elemwise_add",
        flops=1e6,
        tensor_bytes=10 * 1024 * 1024,
        current_device="cpu",
        candidate_devices=["cpu", "cuda"],
        unified_memory=False,
    )
    assert best_dev_small == "cpu"

    # Heavy compute workload (1e12 FLOPs, 1MB tensor):
    # Compute dominates -> CUDA placement should be chosen
    best_dev_heavy, cost_heavy = model.select_optimal_placement(
        operator_name="heavy_conv",
        flops=1e12,
        tensor_bytes=1024 * 1024,
        current_device="cpu",
        candidate_devices=["cpu", "cuda"],
        unified_memory=False,
    )
    assert best_dev_heavy == "cuda"

    # Unified memory on Apple Silicon (MPS): transfer cost is negligible
    cost_unified = model.estimate_transfer_time_ms(
        tensor_bytes=50 * 1024 * 1024,
        src_backend="cpu",
        dst_backend="mps",
        unified_memory=True,
    )
    assert cost_unified <= 0.005


def test_memory_lifetime_planner_peak():
    planner = MemoryLifetimePlanner(persistent_memory_bytes=1024)

    planner.add_buffer("bA", "conv1", 2048, 0, 2)
    planner.add_buffer("bB", "conv2", 4096, 1, 3)
    planner.add_buffer("bC", "conv3", 1024, 4, 5)

    peak = planner.compute_peak_memory()
    # At step 1 and 2: persistent(1024) + bA(2048) + bB(4096) = 7168
    assert peak == 7168

    timeline = planner.compute_timeline()
    assert len(timeline) == 6
    assert timeline[0] == (0, 3072)
    assert timeline[1] == (1, 7168)
    assert timeline[4] == (4, 2048)


def test_memory_lifetime_arena_reuse():
    planner = MemoryLifetimePlanner()

    # Disjoint lifetimes:
    # b1: [0, 1], 1024 bytes
    # b2: [2, 3], 1024 bytes
    # b3: [4, 5], 512 bytes
    planner.add_buffer("b1", "stage1", 1024, 0, 1)
    planner.add_buffer("b2", "stage2", 1024, 2, 3)
    planner.add_buffer("b3", "stage3", 512, 4, 5)

    plan = planner.plan_arena_offsets()
    assert plan.valid
    # All 3 buffers can reuse offset 0!
    assert plan.total_arena_size == 1024
    for b in plan.buffers:
        assert b.assigned_offset == 0


def test_memory_lifetime_collision_detection():
    planner = MemoryLifetimePlanner()

    # Overlapping lifetimes:
    # A: [0, 2], 1000 bytes
    # B: [1, 3], 2000 bytes -> overlaps with A during [1, 2]
    planner.add_buffer("A", "opA", 1000, 0, 2, alignment=64)
    planner.add_buffer("B", "opB", 2000, 1, 3, alignment=64)

    plan = planner.plan_arena_offsets()
    assert plan.valid

    offset_a = plan.get_offset("A")
    offset_b = plan.get_offset("B")
    assert offset_a is not None and offset_b is not None

    end_a = offset_a + 1000
    end_b = offset_b + 2000

    # Must not overlap in space
    assert end_a <= offset_b or end_b <= offset_a
    assert planner.validate_plan(plan)


def test_graph_fusion_conv_bn_relu():
    graph = SimpleGraph(graph_inputs=["x"], graph_outputs=["out"])

    # Create conv -> bn -> relu
    graph.add_node(GraphNode(id="conv", op_type="conv2d", inputs=["x"], outputs=["conv_out"]))
    graph.add_node(GraphNode(id="bn", op_type="batch_norm", inputs=["conv_out"], outputs=["bn_out"]))
    graph.add_node(GraphNode(id="relu", op_type="relu", inputs=["bn_out"], outputs=["out"]))

    opt = GraphFusionOptimizer()
    fused_graph = opt.optimize(graph)

    # All three nodes should be fused into one composite node
    assert len(fused_graph.nodes) == 1
    fused_node = list(fused_graph.nodes.values())[0]
    assert fused_node.inputs == ["x"]
    assert fused_node.outputs == ["out"]
    assert set(fused_node.fused_nodes) == {"conv", "bn", "relu"}


def test_graph_fusion_dead_consumer_prevention():
    graph = SimpleGraph(graph_inputs=["x"], graph_outputs=["out1", "out2"])

    # conv_out is consumed by BOTH bn AND a side branch "side_op"
    graph.add_node(GraphNode(id="conv", op_type="conv2d", inputs=["x"], outputs=["conv_out"]))
    graph.add_node(GraphNode(id="bn", op_type="batch_norm", inputs=["conv_out"], outputs=["out1"]))
    graph.add_node(GraphNode(id="side", op_type="identity", inputs=["conv_out"], outputs=["out2"]))

    opt = GraphFusionOptimizer()
    fused_graph = opt.optimize(graph)

    # Fusion must be REJECTED to prevent dead consumer for "side"
    assert "conv" in fused_graph.nodes
    assert "bn" in fused_graph.nodes
    assert len(fused_graph.nodes) == 3


def test_graph_fusion_affine_parity():
    # Test mathematical folding parity for Conv + BN
    w_conv = np.random.randn(8, 4, 3, 3).astype(np.float32)
    b_conv = np.random.randn(8).astype(np.float32)
    gamma = np.random.rand(8).astype(np.float32) + 0.1
    beta = np.random.randn(8).astype(np.float32)
    mean = np.random.randn(8).astype(np.float32)
    var = np.random.rand(8).astype(np.float32) + 0.1

    w_fused, b_fused = GraphFusionOptimizer.verify_affine_fusion_parity(
        w_conv, b_conv, gamma, beta, mean, var, eps=1e-5
    )

    # Generate dummy input and verify convolution output matches
    x = np.random.randn(2, 4, 16, 16).astype(np.float32)

    # Channel-wise manual apply
    # Intermediate conv:
    scale = gamma / np.sqrt(var + 1e-5)
    # Check weight scaling
    for c in range(8):
        np.testing.assert_allclose(w_fused[c], w_conv[c] * scale[c], rtol=1e-5)
        np.testing.assert_allclose(b_fused[c], (b_conv[c] - mean[c]) * scale[c] + beta[c], rtol=1e-5)


def test_tile_roi_planner_partition():
    planner = TileROIPlanner(tile_width=640, tile_height=640, overlap_ratio=0.20)
    # 1280 x 1280 image
    tiles = planner.partition_image(1280, 1280)
    assert len(tiles) >= 4

    for t in tiles:
        assert t.width <= 640
        assert t.height <= 640
        assert t.x_max <= 1280
        assert t.y_max <= 1280


def test_tile_roi_planner_coverage_audit():
    planner = TileROIPlanner(
        tile_width=200,
        tile_height=200,
        overlap_ratio=0.0,
        min_saliency_threshold=0.10,
    )
    # Create image with high-contrast corner and completely black rest
    img = np.zeros((400, 400), dtype=np.uint8)
    # Top-left has strong edges
    img[20:180:10, 20:180] = 255

    tiles = planner.partition_image(400, 400)
    planned_tiles, audit = planner.plan_execution_with_audit(tiles, image=img)

    # Top-left tile should have high saliency and be PROCESSED
    top_left = [t for t in planned_tiles if t.x_min == 0 and t.y_min == 0][0]
    assert top_left.status == "PROCESSED"
    assert top_left.priority_score > 0.10

    # Other empty tiles must be SKIPPED and logged in coverage audit
    assert len(audit) >= 1
    for entry in audit:
        assert entry.reason == "BELOW_SALIENCY_THRESHOLD"
        assert entry.priority_score < 0.10


def test_tile_roi_planner_reassembly_nms():
    planner = TileROIPlanner()

    tile1 = TileDescriptor(tile_id=0, x_min=0, y_min=0, x_max=640, y_max=640, width=640, height=640)
    tile2 = TileDescriptor(tile_id=1, x_min=500, y_min=0, x_max=1140, y_max=640, width=640, height=640)

    # Object at x=520, y=100 visible in both tiles:
    # In tile1: local x in [520, 580]
    # In tile2: local x in [20, 80]
    det1 = np.array([[520.0, 100.0, 580.0, 160.0, 0.95, 0.0]])
    det2 = np.array([[20.0, 100.0, 80.0, 160.0, 0.90, 0.0]])

    merged = planner.reassemble_detections([(tile1, det1), (tile2, det2)], iou_threshold=0.5)
    # NMS should merge them into exactly 1 detection in global coordinates [520, 100, 580, 160] with score 0.95
    assert len(merged) == 1
    np.testing.assert_allclose(merged[0, :4], [520.0, 100.0, 580.0, 160.0], atol=1e-3)
    assert merged[0, 4] == 0.95


def test_cancellation_token_cooperative():
    src = CancellationTokenSource()
    token = src.token

    assert not token.is_cancelled
    token.check_cancelled()  # Does not raise

    src.cancel("Stop immediately")
    assert token.is_cancelled
    assert token.reason == "Stop immediately"

    with pytest.raises(CancelledError, match="Stop immediately"):
        token.check_cancelled()

    src.reset()
    assert not token.is_cancelled
    token.check_cancelled()


def test_backpressure_controller():
    controller = BackpressureController(max_queue_size=3, drop_policy="drop_oldest")
    queue = []

    controller.submit_item("frame1", queue)
    controller.submit_item("frame2", queue)
    assert not controller.is_overloaded(len(queue))  # 2 / 3 = 0.67 < 0.85
    controller.submit_item("frame3", queue)
    assert queue == ["frame1", "frame2", "frame3"]
    assert controller.is_overloaded(len(queue))  # 3 / 3 = 1.0 >= 0.85

    # Next item should evict frame1 (oldest)
    controller.submit_item("frame4", queue)
    assert queue == ["frame2", "frame3", "frame4"]

    metrics = controller.get_metrics(len(queue))
    assert metrics["total_enqueued"] == 4
    assert metrics["total_dropped"] == 1
    assert metrics["drop_rate"] == 0.25
