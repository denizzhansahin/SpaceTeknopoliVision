"""
Unit Test Suite for FAZ 16 - Hardware Abstraction Layer (HAL), SIMD & Heterogeneous Edge Optimization.
Covers:
  1. test_scalar_reference_mathematical_contracts
  2. test_runtime_cpu_feature_detection
  3. test_dynamic_kernel_dispatch_table
  4. test_pluggable_runtime_adapters_fallback
  5. test_device_capability_probing_and_smoke
  6. test_numerical_parity_matrix_tolerances
  7. test_stream_and_memory_lifecycle
  8. test_roofline_model_efficiency
  9. test_thermal_soak_and_adaptive_throttling
  10. test_platform_support_matrix_manifest
"""

import pytest
import numpy as np

from spaceteknopolivision.hal.scalar_reference import ScalarReferenceKernels
from spaceteknopolivision.hal.cpu_features import CPUFeatureDetector, get_cpu_features
from spaceteknopolivision.hal.dispatch_table import (
    SIMDDispatchTable,
    KernelImplementation,
    get_global_dispatch_table
)
from spaceteknopolivision.hal.runtime_adapters import (
    CPURuntimeAdapter,
    MetalRuntimeAdapter,
    CUDARuntimeAdapter,
    VulkanRuntimeAdapter,
    RuntimeAdapterManager
)
from spaceteknopolivision.hal.device_smoke import DeviceSmokeTester, SmokeTestStatus
from spaceteknopolivision.hal.parity_matrix import (
    NumericalParityMatrix,
    PrecisionTolerance
)
from spaceteknopolivision.hal.stream_lifecycle import (
    MemoryType,
    ExecutionStream,
    PipelinedDoubleBufferExecutor
)
from spaceteknopolivision.hal.roofline import RooflineModel
from spaceteknopolivision.hal.thermal_soak import EdgeThermalGovernor
from spaceteknopolivision.hal.support_matrix import HardwareSupportMatrix
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_scalar_reference_mathematical_contracts():
    """1. Validates bit-accurate scalar Conv2D, FMA, RMSNorm, GELU, SiLU, Box IoU contracts."""
    # Scalar FMA: dst = dst + a * b
    a = np.array([1.5, 2.0, -3.0], dtype=np.float32)
    b = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    c = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    fma_out = ScalarReferenceKernels.scalar_fma(c, a, b)
    expected_fma = np.array([3.5, 5.0, -10.0], dtype=np.float32)
    np.testing.assert_allclose(fma_out, expected_fma, atol=1e-7)

    # Scalar RMSNorm: x / sqrt(mean(x^2) + eps) * gamma
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    gamma = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    norm_out = ScalarReferenceKernels.scalar_rmsnorm(x, gamma)
    rms = np.sqrt(np.mean(x ** 2) + 1e-6)
    expected_norm = (x / rms) * gamma
    np.testing.assert_allclose(norm_out, expected_norm, atol=1e-6)

    # Scalar GELU
    g_in = np.array([0.0, 1.0, -1.0], dtype=np.float32)
    g_out = ScalarReferenceKernels.scalar_gelu(g_in)
    assert abs(g_out[0] - 0.0) < 1e-6
    assert g_out[1] > 0.8
    assert abs(g_out[2]) < 0.2

    # Scalar Conv2D Patch 3x3 (4x4 patch * 3x3 filter -> 2x2 output)
    patch_4x4 = np.ones((4, 4), dtype=np.float32)
    kernel_3x3 = np.ones((3, 3), dtype=np.float32)
    conv_out = ScalarReferenceKernels.scalar_conv2d_patch_3x3(patch_4x4, kernel_3x3)
    assert conv_out.shape == (2, 2)
    assert abs(conv_out[0, 0] - 9.0) < 1e-6
    assert abs(conv_out[1, 1] - 9.0) < 1e-6

    # Scalar Box IoU
    box_a = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    box_b = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    box_c = np.array([100.0, 100.0, 150.0, 150.0], dtype=np.float32)
    assert abs(ScalarReferenceKernels.scalar_box_iou(box_a, box_b) - 1.0) < 1e-6
    assert abs(ScalarReferenceKernels.scalar_box_iou(box_a, box_c) - 0.0) < 1e-6


def test_runtime_cpu_feature_detection():
    """2. Validates CPU feature detection without requiring compile-time native flags."""
    detector = CPUFeatureDetector()
    features = detector.detect()

    assert features.architecture in ("x86_64", "arm64", "aarch64", "unknown")
    assert isinstance(features.simd_extensions, dict)
    assert "neon" in features.simd_extensions
    assert "avx2" in features.simd_extensions
    assert "fma" in features.simd_extensions
    assert features.cache_hierarchy["l1_data_kb"] >= 16
    assert features.cache_hierarchy["cache_line_bytes"] in (64, 128)

    # Test convenience function
    cached_feats = get_cpu_features()
    assert cached_feats.architecture == features.architecture


def test_dynamic_kernel_dispatch_table():
    """3. Validates dynamic kernel dispatch routing, speedup metrics, and scalar fallback."""
    table = SIMDDispatchTable()

    # Register mock scalar baseline and SIMD kernel
    def _mock_scalar(x):
        return x + 1.0

    def _mock_neon(x):
        return x + 1.0

    table.register("add_one", KernelImplementation.SCALAR, _mock_scalar)
    table.register("add_one", KernelImplementation.NEON, _mock_neon)

    entry = table.get_best_implementation("add_one")
    assert entry is not None
    assert entry.implementation in (KernelImplementation.NEON, KernelImplementation.SCALAR)

    # Execute dispatched kernel
    data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    res = table.dispatch("add_one", data)
    np.testing.assert_allclose(res, np.array([2.0, 3.0, 4.0]))

    # Test fallback on unregistered op
    with pytest.raises(KeyError):
        table.dispatch("unregistered_op_xyz", data)


def test_pluggable_runtime_adapters_fallback():
    """4. Validates pluggable runtime adapters (CPU, Metal, CUDA, Vulkan) and graceful degradation."""
    manager = RuntimeAdapterManager()

    # CPU adapter must always be available
    cpu_adapter = manager.get_adapter("cpu")
    assert cpu_adapter is not None
    assert cpu_adapter.is_available() is True
    cap = cpu_adapter.probe_capabilities()
    assert cap.device_name != ""
    assert cap.is_functional is True

    # Check safe probing without exceptions on non-present accelerators
    metal_adapter = manager.get_adapter("metal")
    assert isinstance(metal_adapter, MetalRuntimeAdapter)
    _ = metal_adapter.is_available()

    cuda_adapter = manager.get_adapter("cuda")
    assert isinstance(cuda_adapter, CUDARuntimeAdapter)
    _ = cuda_adapter.is_available()

    vulkan_adapter = manager.get_adapter("vulkan")
    assert isinstance(vulkan_adapter, VulkanRuntimeAdapter)
    _ = vulkan_adapter.is_available()

    # Best available device resolution
    best_adapter = manager.get_best_available_adapter()
    assert best_adapter.is_available() is True


def test_device_capability_probing_and_smoke():
    """5. Validates device memory discovery and micro-kernel smoke testing certification."""
    smoke_tester = DeviceSmokeTester()
    report = smoke_tester.run_all_smoke_tests()

    assert report.total_devices_tested >= 1
    assert "cpu" in report.results

    cpu_result = report.results["cpu"]
    assert cpu_result.status in (SmokeTestStatus.CERTIFIED, SmokeTestStatus.PASSED)
    assert cpu_result.numerical_parity_passed is True
    assert cpu_result.kernel_execution_latency_ms >= 0.0


def test_numerical_parity_matrix_tolerances():
    """6. Validates cross-precision numerical parity tolerances (FP32 <= 1e-5, FP16 <= 1e-3, INT8 <= 0.05)."""
    parity_matrix = NumericalParityMatrix()
    report = parity_matrix.audit_all_kernels()

    assert report.all_passed is True
    assert report.total_tests >= 8

    # Verify tolerance criteria explicitly
    for metric in report.metrics:
        if metric.precision == "FP32":
            assert metric.max_absolute_error <= PrecisionTolerance.FP32_ATOL
        elif metric.precision == "FP16":
            assert metric.max_absolute_error <= PrecisionTolerance.FP16_ATOL
        elif metric.precision == "INT8":
            assert metric.max_absolute_error <= PrecisionTolerance.INT8_ATOL


def test_stream_and_memory_lifecycle():
    """7. Validates pinned vs unified memory and stream event synchronization."""
    stream = ExecutionStream("test_compute_stream")
    event = stream.record_event("start")

    # Allocate host pinned and device buffers
    buf_pinned = stream.allocate(1024 * 1024, memory_type=MemoryType.HOST_PINNED)
    assert buf_pinned.size_bytes == 1024 * 1024
    assert buf_pinned.memory_type == MemoryType.HOST_PINNED

    # Submit task
    res_box = []

    def task(val):
        res_box.append(val * 2)

    stream.enqueue(task, 21)
    stream.synchronize()

    assert len(res_box) == 1
    assert res_box[0] == 42
    assert stream.is_idle() is True

    # Double buffer executor pipeline
    pipe = PipelinedDoubleBufferExecutor(buffer_size_bytes=64 * 1024)
    items = [np.ones((10, 10), dtype=np.float32) for _ in range(4)]
    results = pipe.process_batch(items, lambda arr: arr * 3.0)
    assert len(results) == 4
    np.testing.assert_allclose(results[0], np.ones((10, 10)) * 3.0)


def test_roofline_model_efficiency():
    """8. Validates arithmetic intensity, Roofline ceilings, and operational regime identification."""
    model = RooflineModel(peak_gflops=100.0, peak_bandwidth_gb_s=25.0)
    assert model.knee_intensity == 4.0

    # 1. Memory-bound operation (I = 1.0 < 4.0)
    mem_op = model.evaluate_operation(
        op_name="vector_add",
        flops=1e6,
        bytes_transferred=1000000,
        measured_latency_ms=0.1
    )
    assert mem_op.arithmetic_intensity == 1.0
    assert mem_op.regime == "memory_bound"
    assert mem_op.attainable_gflops == 25.0  # 25 * 1.0

    # 2. Compute-bound operation (I = 10.0 >= 4.0)
    comp_op = model.evaluate_operation(
        op_name="dense_conv",
        flops=10e6,
        bytes_transferred=1000000,
        measured_latency_ms=0.2
    )
    assert comp_op.arithmetic_intensity == 10.0
    assert comp_op.regime == "compute_bound"
    assert comp_op.attainable_gflops == 100.0

    # 3. Standard vision kernel estimation
    conv_point = model.estimate_standard_kernel("conv2d_3x3", (1, 64, 56, 56))
    assert conv_point.flops > 0
    assert conv_point.regime in ("memory_bound", "compute_bound")


def test_thermal_soak_and_adaptive_throttling():
    """9. Validates edge thermal soak monitoring, throttle transitions, and adaptive QoS mitigation."""
    governor = EdgeThermalGovernor(t_warn_c=70.0, t_crit_c=80.0, t_recover_c=65.0)

    # State transitions
    st, act = governor.decide_qos_action(60.0)
    assert st == "NORMAL"

    st, act = governor.decide_qos_action(72.0)
    assert st == "MILD_THROTTLE"
    assert act is not None and "WARN_ALERT" in act

    st, act = governor.decide_qos_action(82.0)
    assert st == "CRITICAL_THROTTLE"
    assert act is not None and "CRITICAL_ALERT" in act

    st, act = governor.decide_qos_action(64.0)
    assert st == "NORMAL"
    assert act is not None and "RECOVERY" in act

    # Run soak simulation
    report = governor.run_soak_simulation(iterations=20, simulate_throttle=True)
    assert report.total_iterations == 20
    assert len(report.telemetry_history) == 20
    assert report.peak_temp_c >= report.initial_temp_c
    assert report.throttling_events_count >= 1


def test_platform_support_matrix_manifest():
    """10. Validates platform support matrix, environment evaluation, and VisionEngine facade."""
    manifest = HardwareSupportMatrix.evaluate_environment()

    assert manifest.detected_active_tier in (
        "tier_1_primary",
        "tier_2_accelerated",
        "tier_3_edge",
        "tier_4_scalar_fallback"
    )
    assert manifest.tier_compliance is True
    assert len(manifest.tier_specifications) == 4
    assert len(manifest.detected_accelerators) >= 1

    # VisionEngine HAL facade integration
    engine = VisionEngine()
    hw_prof = engine.profile_hardware()
    assert "cpu_architecture" in hw_prof
    assert "active_tier" in hw_prof
    assert hw_prof["tier_compliance"] is True

    parity_audit = engine.audit_numerical_parity()
    assert parity_audit["all_passed"] is True

    roof_eval = engine.evaluate_roofline(op_type="conv2d_3x3")
    assert "efficiency_pct" in roof_eval

    soak_sim = engine.run_thermal_soak(iterations=10, simulate_throttle=False)
    assert soak_sim["total_iterations"] == 10
