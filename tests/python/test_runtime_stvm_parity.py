"""Unit and integration tests for STVM runtime artifact, graph parity, and inference engine (Faz X6)."""

import json
import math
import numpy as np
import pytest

from spaceteknopolivision.runtime import (
    STVMManifest,
    PreprocessingGraphSpec,
    QuantizationSpec,
    STVMModelArtifact,
    STVMWriter,
    STVMLoader,
    HEADER_SIZE,
    MAGIC_STVM,
    PreprocessingGraphValidator,
    GraphVersionMismatchError,
    compute_canonical_graph_hash,
    RestoreTransform,
    restore_box_to_original,
    restore_polygon_to_original,
    restore_mask_to_original,
    check_coordinate_restore_parity,
    BackendCapabilityChecker,
    INT8Quantizer,
    evaluate_quantization_regression,
    STVMFuzzer,
    run_stvm_fuzz_suite,
    STVRuntimeResult,
    RuntimeTelemetryTracer,
)


def test_stvm_manifest_validation_and_json():
    prep = PreprocessingGraphSpec(
        graph_version="v1",
        operators=["resize_letterbox", "normalize"],
        target_hw=[640, 640],
    )
    manifest = STVMManifest(
        model_id="stv-net-nano",
        model_version="1.0.0",
        task_flag=3,
        precision_flag=0,
        preprocessing_graph=prep,
        class_map={0: "crop", 1: "weed"},
        dataset_fingerprint="sha256:d_id_synthetic_12345",
    )

    assert manifest.preprocessing_graph.graph_hash != ""
    json_str = manifest.to_json()
    assert "stv-net-nano" in json_str

    # Reload from JSON
    reloaded = STVMManifest.from_json(json_str)
    assert reloaded.model_id == "stv-net-nano"
    assert reloaded.class_map[0] == "crop"
    assert reloaded.class_map[1] == "weed"
    assert reloaded.preprocessing_graph.graph_hash == manifest.preprocessing_graph.graph_hash

    # Invalid task flag rejected
    with pytest.raises(ValueError, match="Invalid task_flag"):
        STVMManifest(model_id="test", model_version="1.0", task_flag=9).validate()

    # Empty model_id rejected
    with pytest.raises(ValueError, match="model_id"):
        STVMManifest(model_id="", model_version="1.0").validate()


def test_stvm_binary_roundtrip():
    manifest = STVMManifest(
        model_id="stv-net-small",
        model_version="1.2.0",
        task_flag=1,
        precision_flag=0,
    )
    graph_json = json.dumps([{"name": "conv1", "type": "Conv2D", "shape": [16, 3, 3, 3]}])
    raw_weights = np.linspace(-1.0, 1.0, 256, dtype=np.float32).tobytes()

    # Write STVM bytes
    stvm_bytes = STVMWriter.write_to_bytes(manifest, graph_json, raw_weights)
    assert len(stvm_bytes) > HEADER_SIZE

    # Load back
    artifact = STVMLoader.load_from_bytes(stvm_bytes)
    assert artifact.header["magic"] == MAGIC_STVM
    assert artifact.header["version_major"] == 1
    assert artifact.header["task_flag"] == 1
    assert artifact.header["precision_flag"] == 0
    # Weights offset 64-byte aligned
    assert artifact.header["weights_offset"] % 64 == 0

    # Weights match bit-for-bit
    assert artifact.weights == raw_weights
    w_arr = artifact.weights_array
    assert len(w_arr) == 256
    assert math.isclose(float(w_arr[0]), -1.0, abs_tol=1e-5)
    assert math.isclose(float(w_arr[-1]), 1.0, abs_tol=1e-5)


def test_preprocessing_graph_hash_and_parity():
    ops1 = ["resize_letterbox", "normalize"]
    ops2 = ["resize_letterbox", "normalize"]
    ops3 = ["resize_letterbox", "clahe", "normalize"]

    hash1 = compute_canonical_graph_hash(ops1, [640, 640])
    hash2 = compute_canonical_graph_hash(ops2, [640, 640])
    hash3 = compute_canonical_graph_hash(ops3, [640, 640])

    assert hash1 == hash2
    assert hash1 != hash3

    validator = PreprocessingGraphValidator(strict_mode=True)
    res_ok = validator.verify_parity(hash1, hash2)
    assert res_ok.is_valid is True

    # Strict mode raises error on mismatch
    with pytest.raises(GraphVersionMismatchError):
        validator.verify_parity(hash1, hash3)

    # Permissive mode activates fallback
    fallback_val = PreprocessingGraphValidator(strict_mode=False)
    res_fallback = fallback_val.verify_parity(hash1, hash3)
    assert res_fallback.is_valid is False
    assert res_fallback.has_fallback_activated is True


def test_coordinate_restore_parity_with_cpp():
    # 1920x1080 original image -> 640x640 letterboxed
    # scale = 640 / 1920 = 1/3 = 0.3333333
    # pad_x = 0, pad_y = (640 - 360) / 2 = 140
    transform = RestoreTransform.from_letterbox((1080, 1920), (640, 640))
    assert math.isclose(transform.scale_x, 1.0 / 3.0, rel_tol=1e-5)
    assert math.isclose(transform.pad_x, 0.0, abs_tol=1e-5)
    assert math.isclose(transform.pad_y, 140.0, abs_tol=1e-5)

    # Model box: [100, 140, 200, 260]
    # Restored: x1 = 100*3 = 300, y1 = (140-140)*3 = 0, x2 = 200*3 = 600, y2 = (260-140)*3 = 360
    model_box = [100.0, 140.0, 200.0, 260.0]
    restored_box = restore_box_to_original(model_box, transform)

    assert math.isclose(restored_box[0], 300.0, abs_tol=1e-4)
    assert math.isclose(restored_box[1], 0.0, abs_tol=1e-4)
    assert math.isclose(restored_box[2], 600.0, abs_tol=1e-4)
    assert math.isclose(restored_box[3], 360.0, abs_tol=1e-4)

    # Parity with C++ result
    cpp_box = [300.0, 0.0, 600.0, 360.0]
    assert check_coordinate_restore_parity(model_box, transform, cpp_box, tolerance=1e-4) is True

    # Polygon restore
    poly = [(100.0, 140.0), (200.0, 260.0)]
    restored_poly = restore_polygon_to_original(poly, transform)
    assert math.isclose(restored_poly[0][0], 300.0, abs_tol=1e-4)
    assert math.isclose(restored_poly[1][1], 360.0, abs_tol=1e-4)

    # Mask restore
    model_mask = np.zeros((640, 640), dtype=np.uint8)
    model_mask[140:500, :640] = 1
    orig_mask = restore_mask_to_original(model_mask, transform)
    assert orig_mask.shape == (1080, 1920)
    assert np.all(orig_mask == 1)


def test_backend_capabilities():
    caps = BackendCapabilityChecker.detect_host_capabilities()
    assert caps.os_name != ""
    assert caps.active_backend in caps.available_backends
    assert caps.supports_int8 is True

    # Validate compatibility
    compat, backend, msg = BackendCapabilityChecker.validate_compatibility(
        required_precision_flag=0,  # FP32
        required_backends=["cpu_simd"],
        caps=caps,
    )
    assert compat is True
    assert backend == "cpu_simd"


def test_quantization_minmax_and_regression_gate():
    np.random.seed(42)
    data = np.random.uniform(-10.0, 10.0, size=(100, 10)).astype(np.float32)

    params = INT8Quantizer.calibrate_minmax(data)
    assert params.scale > 0.0
    assert params.zero_point == 0

    # Quantize and dequantize
    q = INT8Quantizer.quantize(data, params.scale)
    assert q.dtype == np.int8
    assert np.min(q) >= -128
    assert np.max(q) <= 127

    x_hat = INT8Quantizer.dequantize(q, params.scale)
    # Quantization error is bounded by scale / 2
    max_err = float(np.max(np.abs(data - x_hat)))
    assert max_err <= (params.scale / 2.0) + 1e-5

    # Test KL divergence calibration
    kl_params = INT8Quantizer.calibrate_kl_divergence(data, num_bins=256, num_quant_bins=64)
    assert kl_params.scale > 0.0

    # Test regression gate
    rep_pass = evaluate_quantization_regression(fp32_metric=0.85, int8_metric=0.835, max_tolerance=0.03)
    assert rep_pass.passed_gate is True
    assert math.isclose(rep_pass.delta_m, 0.015, abs_tol=1e-4)

    rep_fail = evaluate_quantization_regression(fp32_metric=0.85, int8_metric=0.79, max_tolerance=0.03)
    assert rep_fail.passed_gate is False


def test_stvm_fuzzing_suite_safety():
    results = run_stvm_fuzz_suite(STVMLoader.load_from_bytes)
    assert len(results) >= 6
    # All corrupted scenarios must be safely rejected without unhandled crash
    for scenario, rejected_safely in results.items():
        assert rejected_safely is True, f"Scenario '{scenario}' failed safe rejection!"


def test_runtime_telemetry_tracer():
    tracer = RuntimeTelemetryTracer(
        model_id="stv-net-small",
        model_version="1.0.0",
        input_frame_id=42,
        backend="apple_silicon",
        preprocess_hash="sha256:abcd",
    )

    tracer.start_stage("preprocess")
    # Simulate short work
    x = sum(range(1000))
    tracer.end_stage()

    tracer.start_stage("model")
    y = sum(range(2000))
    tracer.end_stage()

    result = tracer.finalize(memory_peak_bytes=1024 * 1024)
    assert result.model_id == "stv-net-small"
    assert result.input_frame_id == 42
    assert result.backend == "apple_silicon"
    assert "preprocess" in result.latency_ms
    assert "model" in result.latency_ms
    assert "total" in result.latency_ms
    assert result.result_status == "ok"

    d = result.to_dict()
    assert d["memory_peak_bytes"] == 1024 * 1024
    json_str = result.to_json()
    assert "apple_silicon" in json_str
