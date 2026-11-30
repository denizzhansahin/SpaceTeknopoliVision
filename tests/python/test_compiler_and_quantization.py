"""SpaceTeknopoliVision - Phase Y8 Compiler & Quantization Test Suite.

Tests:
1. Calibration Observers: MinMax, MovingAverage, and Histogram KL-divergence.
2. PTQ & QAT: PostTrainingQuantizer, FakeQuantize STE backward, prepare_qat, convert_qat.
3. Quantization Deployment Gate: Aggregate and subgroup tolerance checks.
4. Structured Pruner & Sparsity Report: L1/L2 and Taylor importance, channel pruning.
5. Dynamic Shape Profiles: Validation, REJECT policy, and RESIZE_PAD letterbox fallback.
6. Compiler Pass Manager & GraphDiff: DCE, constant folding, ConvBNReLU fusion, hash diff.
7. CompileCache: Key generation, hit/miss metrics, and capacity management.

Zero external vision library dependencies.
"""

import pytest
import numpy as np
import torch
import torch.nn as nn

from spaceteknopolivision.quantization.observer import (
    MinMaxObserver,
    MovingAverageObserver,
    HistogramObserver,
)
from spaceteknopolivision.quantization.ptq import (
    PostTrainingQuantizer,
)
from spaceteknopolivision.quantization.qat_prepare import (
    FakeQuantize,
    QATConv2d,
    QATLinear,
    prepare_qat,
)
from spaceteknopolivision.quantization.qat_convert import (
    convert_qat,
)
from spaceteknopolivision.quantization.deployment_gate import (
    QuantizationDeploymentGate,
)
from spaceteknopolivision.optimization.pruning import (
    StructuredPruner,
    SparsityReport,
)
from spaceteknopolivision.compiler.shape_profiles import (
    ProfileFallbackPolicy,
    InvalidShapeError,
    ShapeProfile,
)
from spaceteknopolivision.scheduler.graph_fusion_rules import (
    SimpleGraph,
    GraphNode,
)
from spaceteknopolivision.compiler.graph_diff import (
    GraphDiff,
)
from spaceteknopolivision.compiler.pass_manager import (
    PassManager,
    DeadCodeEliminationPass,
    ConstantFoldingPass,
    ConvBNReluFusionPass,
)
from spaceteknopolivision.compiler.compile_cache import (
    CompileCache,
)


class TinyConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(8 * 4 * 4, 4)

    def forward(self, x):
        h = self.relu(self.conv(x))
        # Adaptive pooling to 4x4
        h = nn.functional.adaptive_avg_pool2d(h, (4, 4))
        h = torch.flatten(h, 1)
        return self.fc(h)


class TestObservers:
    def test_minmax_observer_symmetric(self):
        obs = MinMaxObserver(is_symmetric=True, num_bits=8)
        data = torch.tensor([-12.7, 0.0, 6.35, 12.7])
        obs.update(data)
        scale, zp = obs.calculate_qparams()

        assert pytest.approx(scale, rel=1e-3) == 0.1
        assert zp == 0

    def test_minmax_observer_asymmetric(self):
        obs = MinMaxObserver(is_symmetric=False, num_bits=8)
        data = torch.tensor([0.0, 25.5])
        obs.update(data)
        scale, zp = obs.calculate_qparams()

        assert pytest.approx(scale, rel=1e-3) == 0.1
        assert zp == 0

    def test_moving_average_observer(self):
        obs = MovingAverageObserver(momentum=0.5, is_symmetric=True, num_bits=8)
        obs.update(torch.tensor([-10.0, 10.0]))
        # Next batch has larger range
        obs.update(torch.tensor([-20.0, 20.0]))
        # EMA smoothed max should be 0.5 * 10 + 0.5 * 20 = 15.0
        scale, _ = obs.calculate_qparams()
        assert pytest.approx(scale, rel=1e-2) == (15.0 / 127.0)

    def test_histogram_observer_kl_divergence(self):
        obs = HistogramObserver(num_bins=256, is_symmetric=True, num_bits=8)
        torch.manual_seed(42)
        # Normal distribution with some extreme outliers
        data = torch.randn(1000)
        data[0] = 50.0  # extreme outlier
        obs.update(data)

        scale, zp = obs.calculate_qparams()
        # Scale should clip outlier rather than scale to 50 / 127
        assert scale < (50.0 / 127.0)
        assert zp == 0


class TestPTQAndQAT:
    def test_ptq_calibration_and_quantization(self):
        model = TinyConvNet()
        ptq = PostTrainingQuantizer(is_symmetric=True, per_channel=False)

        # Calibrate with dummy batches
        data = [torch.randn(2, 3, 16, 16) for _ in range(3)]
        qparams = ptq.calibrate(model, data, num_batches=3)
        assert len(qparams) > 0

        quant_weights = ptq.quantize_weights(model)
        assert "conv.weight" in quant_weights
        assert quant_weights["conv.weight"]["quantized_weight"].dtype == np.int8

        err_report = ptq.evaluate_quantization_error(model, quant_weights, data[0])
        assert err_report["mse"] >= 0.0
        assert err_report["sqnr_db"] > 10.0  # Quality signal to noise

    def test_fake_quantize_ste_autograd(self):
        fq = FakeQuantize(is_symmetric=True, num_bits=8)
        x = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)

        y = fq(x)
        # Verify forward output is close to x
        assert torch.allclose(y, x, atol=0.1)

        loss = y.sum()
        loss.backward()

        # Straight-Through Estimator passes gradient through (grad == 1.0)
        assert x.grad is not None
        assert torch.allclose(x.grad, torch.ones_like(x), atol=1e-5)

    def test_prepare_qat_and_convert(self):
        model = TinyConvNet()
        prepared = prepare_qat(model)

        assert isinstance(prepared.conv, QATConv2d)
        assert isinstance(prepared.fc, QATLinear)

        # Forward pass during training to update observers
        x = torch.randn(2, 3, 16, 16)
        out = prepared(x)
        assert out.shape == (2, 4)

        # Convert to quantized manifest
        manifest = convert_qat(prepared)
        assert manifest["precision"] == "INT8"
        assert "conv" in manifest["layers"]
        assert manifest["layers"]["conv"]["weight_int8"].dtype == np.int8


class TestDeploymentGate:
    def test_deployment_gate_pass(self):
        gate = QuantizationDeploymentGate(max_aggregate_tolerance=0.03, max_subgroup_tolerance=0.05)
        fp32_metrics = {"mAP_50": 0.85}
        int8_metrics = {"mAP_50": 0.835} # drop 0.015 <= 0.03

        res = gate.evaluate(fp32_metrics, int8_metrics)
        assert res.passed is True
        assert res.delta_q == pytest.approx(0.015, abs=1e-4)

    def test_deployment_gate_fail_aggregate(self):
        gate = QuantizationDeploymentGate(max_aggregate_tolerance=0.02)
        fp32_metrics = {"mAP_50": 0.85}
        int8_metrics = {"mAP_50": 0.81} # drop 0.04 > 0.02

        res = gate.evaluate(fp32_metrics, int8_metrics)
        assert res.passed is False

    def test_deployment_gate_fail_subgroup_collapse(self):
        gate = QuantizationDeploymentGate(max_aggregate_tolerance=0.03, max_subgroup_tolerance=0.05)
        fp32_metrics = {"mAP_50": 0.85}
        int8_metrics = {"mAP_50": 0.83} # agg drop 0.02 <= 0.03

        fp32_subs = {"vehicle": 0.90, "pedestrian": 0.80}
        int8_subs = {"vehicle": 0.89, "pedestrian": 0.72} # pedestrian dropped 0.08 > 0.05!

        res = gate.evaluate(
            fp32_metrics,
            int8_metrics,
            fp32_subgroups=fp32_subs,
            int8_subgroups=int8_subs,
        )
        assert res.passed is False
        assert res.subgroups_passed is False
        assert "pedestrian" in res.reason


class TestStructuredPruning:
    def test_l1_channel_pruning(self):
        conv = nn.Conv2d(3, 4, kernel_size=1, bias=False)
        with torch.no_grad():
            conv.weight[0] = 10.0 # highest
            conv.weight[1] = 5.0
            conv.weight[2] = 2.0
            conv.weight[3] = 0.1  # lowest

        pruner = StructuredPruner(importance_method="l1")
        # Prune 25% (1 out of 4 channels -> channel 3)
        keep_mask = pruner.prune_layer(conv, prune_ratio=0.25)

        assert keep_mask[0].item() is True
        assert keep_mask[3].item() is False
        assert (conv.weight[3] == 0).all()

    def test_sparsity_report(self):
        model = nn.Sequential(
            nn.Linear(4, 4, bias=False),
        )
        with torch.no_grad():
            model[0].weight[0, :] = 0.0 # 1 zero row out of 4 -> 4 zeros out of 16 = 25%

        pruner = StructuredPruner()
        report = pruner.compute_sparsity_report(model)

        assert report.total_parameters == 16
        assert report.pruned_parameters == 4
        assert report.sparsity_percentage == 25.0
        assert report.pruned_channels_count == 1


class TestShapeProfiles:
    def test_shape_profile_validation_and_reject(self):
        prof = ShapeProfile(
            profile_name="stv_stream",
            min_shape=(1, 3, 224, 224),
            opt_shape=(1, 3, 640, 640),
            max_shape=(4, 3, 1024, 1024),
            fallback_policy=ProfileFallbackPolicy.REJECT,
        )

        valid_tensor = torch.zeros(1, 3, 640, 640)
        assert prof.apply_policy(valid_tensor) is valid_tensor

        oversized_tensor = torch.zeros(8, 3, 640, 640)
        with pytest.raises(InvalidShapeError):
            prof.apply_policy(oversized_tensor)

    def test_shape_profile_resize_pad_fallback(self):
        prof = ShapeProfile(
            min_shape=(1, 3, 300, 300),
            opt_shape=(1, 3, 640, 640),
            max_shape=(1, 3, 800, 800),
            fallback_policy=ProfileFallbackPolicy.RESIZE_PAD,
        )

        # Input smaller than min_shape: (1, 3, 100, 200)
        small_tensor = torch.randn(1, 3, 100, 200)
        padded = prof.apply_policy(small_tensor)

        # Output must be padded to opt_shape (1, 3, 640, 640)
        assert padded.shape == (1, 3, 640, 640)


class TestPassManagerAndGraphDiff:
    def test_pass_manager_pipeline_and_diff(self):
        graph = SimpleGraph(graph_inputs=["x"], graph_outputs=["out"])

        # Node 1: Conv2D (x -> conv_out)
        conv = GraphNode(id="conv1", op_type="Conv2D", inputs=["x"], outputs=["conv_out"])
        # Node 2: BatchNorm (conv_out -> bn_out)
        bn = GraphNode(id="bn1", op_type="BatchNorm", inputs=["conv_out"], outputs=["bn_out"])
        # Node 3: ReLU (bn_out -> out)
        relu = GraphNode(id="relu1", op_type="ReLU", inputs=["bn_out"], outputs=["out"])
        # Node 4: Dead node (unused)
        dead = GraphNode(id="dead1", op_type="Identity", inputs=["x"], outputs=["dead_out"])

        graph.add_node(conv)
        graph.add_node(bn)
        graph.add_node(relu)
        graph.add_node(dead)

        assert len(graph.nodes) == 4

        pm = PassManager()
        opt_graph, diff = pm.optimize(graph)

        # Dead node eliminated, Conv+BN+ReLU fused into 1 node -> exactly 1 node remains
        assert len(opt_graph.nodes) == 1
        assert diff.is_modified is True
        assert diff.original_node_count == 4
        assert diff.optimized_node_count == 1

        fused_node = next(iter(opt_graph.nodes.values()))
        assert fused_node.op_type == "FusedConvBNRelu"


class TestCompileCache:
    def test_cache_hits_and_eviction(self):
        cache = CompileCache(max_entries=2)
        prof1 = ShapeProfile(profile_name="p1", opt_shape=(1, 3, 640, 640))
        prof2 = ShapeProfile(profile_name="p2", opt_shape=(1, 3, 320, 320))

        assert cache.get("hash_abc", prof1) is None
        assert cache.misses == 1

        cache.put("hash_abc", prof1, "plan_1")
        res = cache.get("hash_abc", prof1)
        assert res == "plan_1"
        assert cache.hits == 1

        # Fill to capacity
        cache.put("hash_xyz", prof2, "plan_2")
        assert cache.size == 2

        # Adding 3rd item evicts first item
        prof3 = ShapeProfile(profile_name="p3", opt_shape=(1, 3, 512, 512))
        cache.put("hash_new", prof3, "plan_3")
        assert cache.size == 2
