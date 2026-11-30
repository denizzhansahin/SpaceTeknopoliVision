"""
SpaceTeknopoliVision - FAZ 6 STV-CV Operator Integration Pack Test Suite.

Verifies:
1. Capability matrix introspection across all 42 operators and 6 canonical domains.
2. Canonical choices disambiguation contract and resolutions.
3. FilterAdapter operations (Gaussian, Sobel, CLAHE, Adaptive threshold, Otsu).
4. MorphologyAdapter operations (Erode, Dilate, Open, Close, CCL, Thinning).
5. GeometryPrimitiveAdapter operations (Convex Hull, Min Area Rect, Circle, Ellipse, Line).
6. FeatureDetectorAdapter operations (Canny-Scharr, FAST, ORB, Harris).
7. MotionTrackerAdapter stateful video tracking with StreamContext.
8. RestorationSpectralAdapter operations (DCT 2D, IDCT 2D, Inpaint, Phase Correlate).
9. Multi-stage VisionGraph DAG pipeline (CLAHE -> Canny-Scharr -> Close -> CCL).
10. Operator parameter schema validation and CPU benchmark artifact export.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pytest

from spaceteknopolivision.bridge.exceptions import STVInvalidArgumentError
import spaceteknopolivision.cv as scv
from spaceteknopolivision.cv.canonical_choices import (
    CanonicalChoice,
    CANONICAL_RESOLUTIONS,
    get_canonical_resolution,
    list_canonical_choices,
    resolve_operator,
)
from spaceteknopolivision.cv.capability_matrix import (
    CANONICAL_DOMAINS,
    build_capability_matrix,
    generate_matrix_json,
    generate_matrix_markdown,
)
from spaceteknopolivision.vision.adapters import (
    FilterAdapter,
    MorphologyAdapter,
    GeometryPrimitiveAdapter,
    FeatureDetectorAdapter,
    MotionTrackerAdapter,
    RestorationSpectralAdapter,
    make_adapter_node,
)
from spaceteknopolivision.vision.graph import StreamContext, VisionGraph
from spaceteknopolivision.vision.operator_registry import OpSpec, OperatorRegistry


def test_capability_matrix_completeness():
    """Validates capability matrix introspection of all 42 operators across 6 domains."""
    matrix = build_capability_matrix()
    summary = matrix["summary"]

    assert summary["total_operators"] == 42
    assert summary["callable_coverage_percent"] == 100.0

    # Ensure all 6 canonical domains exist and have registered operators
    domain_counts = summary["domain_counts"]
    for domain in CANONICAL_DOMAINS:
        assert domain in domain_counts
        assert domain_counts[domain] > 0, f"Domain {domain} has 0 operators"

    # Total across canonical domains must equal 42
    total_domain_ops = sum(domain_counts[d] for d in CANONICAL_DOMAINS)
    assert total_domain_ops == 42

    # Verify JSON and Markdown generation
    json_path = generate_matrix_json()
    md_path = generate_matrix_markdown()

    assert Path(json_path).is_file()
    assert Path(md_path).is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["summary"]["total_operators"] == 42


def test_canonical_choices_and_disambiguation():
    """Validates architectural resolutions for overlapping native CV operators."""
    choices = list_canonical_choices()
    assert len(choices) >= 5

    keys = [c.name for c in choices]
    assert "resize_vs_letterbox" in keys
    assert "canny_vs_canny_scharr" in keys
    assert "inpaint_fmm_vs_navier_stokes" in keys
    assert "optical_flow_sparse_vs_dense" in keys
    assert "bbdt_ccl_vs_standard" in keys

    # Test get_canonical_resolution
    c1 = get_canonical_resolution("resize_vs_letterbox")
    assert c1 is not None
    assert c1.canonical_op == "scv.letterbox"
    assert c1.alternative_op == "scv.resize"
    assert len(c1.rationale) > 20

    # Test resolve_operator
    assert resolve_operator("resize_vs_letterbox") == "scv.letterbox"
    assert resolve_operator("canny_vs_canny_scharr") == "scv.canny_scharr"
    assert resolve_operator("inpaint_fmm_vs_navier_stokes") == "scv.inpaint_fmm"
    assert resolve_operator("non_existing_choice") == "non_existing_choice"


def test_filter_adapter_domain():
    """Tests FilterAdapter on Gaussian, Sobel, CLAHE, Adaptive threshold, and Otsu threshold."""
    img_rgb = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)

    # 1. Gaussian Blur
    f_gauss = FilterAdapter(filter_type="gaussian_blur", ksize=3, sigma=1.0)
    out_gauss = f_gauss(img_rgb)
    assert out_gauss.shape == img_rgb.shape

    # 2. Sobel Edge Magnitude
    f_sobel = FilterAdapter(filter_type="sobel")
    out_sobel = f_sobel(img_rgb)
    assert out_sobel.shape == (64, 64)

    # 3. CLAHE
    f_clahe = FilterAdapter(filter_type="clahe", clip_limit=2.0)
    out_clahe = f_clahe(img_rgb)
    assert out_clahe.shape == img_rgb.shape

    # 4. Adaptive Threshold
    f_adapt = FilterAdapter(filter_type="adaptive_threshold", block_size=11, C=2.0)
    out_adapt = f_adapt(img_rgb)
    assert out_adapt.shape == (64, 64)

    # 5. Otsu Threshold
    f_otsu = FilterAdapter(filter_type="otsu_threshold")
    out_otsu = f_otsu(img_rgb)
    assert out_otsu.shape == (64, 64)
    assert set(np.unique(out_otsu)).issubset({0, 255})


def test_morphology_adapter_domain():
    """Tests MorphologyAdapter on Erode, Dilate, Open, Close, CCL, and Thinning."""
    binary_img = (np.random.rand(64, 64) > 0.6).astype(np.uint8) * 255

    # 1. Open
    m_open = MorphologyAdapter(op="open", kernel_size=3)
    out_open = m_open(binary_img)
    assert out_open.shape == (64, 64)

    # 2. Close
    m_close = MorphologyAdapter(op="close", kernel_size=3)
    out_close = m_close(binary_img)
    assert out_close.shape == (64, 64)

    # 3. Erode & Dilate
    m_erode = MorphologyAdapter(op="erode", kernel_size=3)
    out_erode = m_erode(binary_img)
    assert out_erode.shape == (64, 64)

    m_dilate = MorphologyAdapter(op="dilate", kernel_size=3)
    out_dilate = m_dilate(binary_img)
    assert out_dilate.shape == (64, 64)

    # 4. Connected Components Labeling (CCL)
    m_ccl = MorphologyAdapter(op="ccl", connectivity=8)
    labels = m_ccl(binary_img)
    assert labels.shape == (64, 64)
    assert labels.dtype in (np.int32, np.int64, np.uint32)

    # 5. Thinning
    m_thin = MorphologyAdapter(op="thinning")
    thinned = m_thin(binary_img)
    assert thinned.shape == (64, 64)


def test_geometry_primitive_adapter_domain():
    """Tests GeometryPrimitiveAdapter on Convex Hull, Min Area Rect, Circle, Ellipse, Line."""
    pts = np.array(
        [[10.0, 10.0], [10.0, 50.0], [50.0, 50.0], [50.0, 10.0], [30.0, 30.0]],
        dtype=np.float32,
    )

    # 1. Convex Hull
    g_hull = GeometryPrimitiveAdapter(primitive="convex_hull")
    hull = g_hull(pts)
    assert len(hull) >= 3

    # 2. Min Area Rect (OBB)
    g_rect = GeometryPrimitiveAdapter(primitive="min_area_rect")
    rect = g_rect(pts)
    assert len(rect) == 3  # (center, size, angle)

    # 3. Min Enclosing Circle
    g_circ = GeometryPrimitiveAdapter(primitive="min_enclosing_circle")
    circ = g_circ(pts)
    assert len(circ) == 2  # (center, radius)
    center, radius = circ
    assert radius > 0

    # 4. Fit Line
    g_line = GeometryPrimitiveAdapter(primitive="fit_line")
    line = g_line(pts)
    assert len(line) in (4, 2)  # direction and point or slope/intercept


def test_feature_detector_adapter_domain():
    """Tests FeatureDetectorAdapter on Canny-Scharr, FAST, ORB, and Harris."""
    img_rgb = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)

    # 1. Canny-Scharr
    feat_canny = FeatureDetectorAdapter(method="canny_scharr", low_thresh=50.0, high_thresh=150.0)
    edges = feat_canny(img_rgb)
    assert edges.shape == (64, 64)

    # 2. FAST Corner Detector
    feat_fast = FeatureDetectorAdapter(method="fast", threshold=20)
    kps_fast = feat_fast(img_rgb)
    assert isinstance(kps_fast, (list, np.ndarray))

    # 3. ORB Feature Engine
    feat_orb = FeatureDetectorAdapter(method="orb", n_features=50)
    orb_res = feat_orb(img_rgb)
    assert isinstance(orb_res, (tuple, dict, list))

    # 4. Harris Corners
    feat_harris = FeatureDetectorAdapter(method="harris")
    harris_resp = feat_harris(img_rgb)
    assert harris_resp.shape == (64, 64)


def test_motion_tracker_adapter_with_stream_context():
    """Tests MotionTrackerAdapter with stateful MOG2 across video frames in StreamContext."""
    ctx_a = StreamContext(stream_id=101)
    ctx_b = StreamContext(stream_id=202)

    tracker = MotionTrackerAdapter(mode="mog2", history=50, var_threshold=16.0)

    # Send static frames to stream A
    bg_frame = np.ones((64, 64, 3), dtype=np.uint8) * 100
    for _ in range(5):
        fg = tracker(bg_frame, stream_context=ctx_a)
        assert fg.shape == (64, 64)

    # Stream A state must be stored in context
    assert ctx_a.has_state("mog2_subtractor")
    # Stream B must remain untouched
    assert not ctx_b.has_state("mog2_subtractor")

    # Introduce moving target in stream A
    fg_frame = bg_frame.copy()
    fg_frame[20:40, 20:40] = 250
    fg_mask_a = tracker(fg_frame, stream_context=ctx_a)
    assert fg_mask_a.shape == (64, 64)
    # Target region should be detected as foreground
    assert np.sum(fg_mask_a[20:40, 20:40] > 0) > 50


def test_restoration_spectral_adapter_domain():
    """Tests RestorationSpectralAdapter on DCT 2D, IDCT 2D, Inpainting, and Phase Correlate."""
    gray = (np.random.rand(64, 64) * 255).astype(np.float32)

    # 1. DCT 2D and IDCT 2D
    spec_dct = RestorationSpectralAdapter(operation="dct_2d")
    spec_idct = RestorationSpectralAdapter(operation="idct_2d")

    freq = spec_dct(gray)
    assert freq.shape == (64, 64)

    recon = spec_idct(freq)
    assert recon.shape == (64, 64)
    # Invertible spectral decomposition
    assert np.allclose(gray, recon, atol=1e-1)

    # 2. Phase Correlate
    shift_img = np.roll(gray, shift=(2, 3), axis=(0, 1))
    spec_phase = RestorationSpectralAdapter(operation="phase_correlate")
    dx, dy = spec_phase(gray, shift_img)
    assert isinstance(dx, float) and isinstance(dy, float)

    # 3. Inpainting (FMM)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[30:35, 30:35] = 255
    spec_inpaint = RestorationSpectralAdapter(operation="inpaint_fmm", inpaint_radius=3.0)
    inpainted = spec_inpaint(gray.astype(np.uint8), mask=mask)
    assert inpainted.shape == (64, 64)


def test_multistage_cv_visiongraph_dag():
    """
    Constructs and executes a 4-stage VisionGraph DAG pipeline:
    Input Image -> CLAHE Filter -> Canny-Scharr Edge -> Morphology Close -> BBDT CCL.
    """
    graph = VisionGraph()

    # Stage 1: CLAHE enhancement
    node_clahe = make_adapter_node(
        "stage1_clahe",
        "filter",
        filter_type="clahe",
        clip_limit=2.0,
    )
    graph.add_node(node_clahe)

    # Stage 2: Canny-Scharr edge detection
    node_canny = make_adapter_node(
        "stage2_canny",
        "feature_detector",
        inputs=["stage1_clahe"],
        method="canny_scharr",
        low_thresh=40.0,
        high_thresh=120.0,
    )
    graph.add_node(node_canny)

    # Stage 3: Morphological closing to bridge edge gaps
    node_close = make_adapter_node(
        "stage3_close",
        "morphology",
        inputs=["stage2_canny"],
        op="close",
        kernel_size=3,
    )
    graph.add_node(node_close)

    # Stage 4: Connected Component Labeling
    node_ccl = make_adapter_node(
        "stage4_ccl",
        "morphology",
        inputs=["stage3_close"],
        op="ccl",
        connectivity=8,
    )
    graph.add_node(node_ccl)

    # Execute graph on synthetic test image
    test_img = np.zeros((128, 128, 3), dtype=np.uint8)
    test_img[30:70, 30:70] = 200  # Rectangle object 1
    test_img[80:110, 80:110] = 180  # Rectangle object 2

    final_labels, trace = graph.execute(test_img)

    assert final_labels.shape == (128, 128)
    assert len(trace.node_traces) == 4
    for nt in trace.node_traces:
        assert nt.status == "OK"
        assert nt.duration_ms >= 0.0

    assert trace.node_traces[0].node_id == "stage1_clahe"
    assert trace.node_traces[1].node_id == "stage2_canny"
    assert trace.node_traces[2].node_id == "stage3_close"
    assert trace.node_traces[3].node_id == "stage4_ccl"


def test_operator_parameter_schema_validation_and_benchmarks():
    """
    Tests OpSpec parameter validation and exports CPU micro-benchmarks
    to artifacts/verification/cv_operator_benchmarks.json.
    """
    reg = OperatorRegistry.instance()
    spec, fn = reg.get("stv.cv.adaptive_threshold.v1")

    # 1. Test valid parameters with defaults filled
    validated = spec.validate_params({"max_value": 255})
    assert validated["max_value"] == 255.0  # float conversion
    assert validated["block_size"] == 11   # schema default applied
    assert validated["method"] == "gaussian"

    # 2. Test type validation failure
    with pytest.raises(STVInvalidArgumentError):
        spec.validate_params({"max_value": "invalid_string_instead_of_number"})

    # 3. CPU Micro-benchmark execution across representative operators
    bench_img = (np.random.rand(128, 128, 3) * 255).astype(np.uint8)
    bench_gray = bench_img[..., 0].astype(np.float32)

    benchmark_records = []

    bench_ops = [
        ("stv.cv.clahe_radiometry.v1", lambda: scv.clahe(bench_img, clip_limit=2.0)),
        ("stv.cv.canny_scharr_edge.v1", lambda: scv.canny_scharr(bench_img, 50.0, 150.0)),
        ("stv.cv.morphology_vanherk.v1", lambda: scv.morphology_open(bench_img[..., 0], ksize=3)),
        ("stv.cv.dct_engine.v1", lambda: scv.dct_2d(bench_gray)),
        ("stv.cv.connected_components_bbdt.v1", lambda: scv.connected_components((bench_img[..., 0] > 128).astype(np.uint8))),
    ]

    for op_id, op_lambda in bench_ops:
        # Warmup
        for _ in range(3):
            op_lambda()

        # Timed runs
        iterations = 10
        t0 = time.perf_counter()
        for _ in range(iterations):
            op_lambda()
        t1 = time.perf_counter()

        avg_latency_ms = ((t1 - t0) / iterations) * 1000.0
        fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0.0

        benchmark_records.append({
            "op_id": op_id,
            "iterations": iterations,
            "avg_latency_ms": round(avg_latency_ms, 3),
            "estimated_fps": round(fps, 1),
            "device": "cpu",
            "resolution": [128, 128],
        })

    benchmark_artifact = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": "cpu",
        "benchmark_count": len(benchmark_records),
        "results": benchmark_records,
    }

    out_file = Path("artifacts/verification/cv_operator_benchmarks.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_artifact, f, indent=2)

    assert out_file.is_file()
    assert len(benchmark_records) == 5
    for rec in benchmark_records:
        assert rec["avg_latency_ms"] >= 0.0
