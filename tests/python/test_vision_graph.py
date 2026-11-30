"""SpaceTeknopoliVision - Unit Tests for OperatorRegistry and VisionPipeline (Phase X2).

Tests OperatorRegistry 42 modules, VisionPipeline execution, GraphTrace telemetry,
JSON serialization, and VisionEngine pipeline integration.
"""

import json
import numpy as np
import pytest

from spaceteknopolivision.bridge.exceptions import STVInvalidArgumentError
from spaceteknopolivision.vision.operator_registry import OpSpec, OperatorRegistry
from spaceteknopolivision.vision.graph import (
    Node,
    NodeTrace,
    GraphTrace,
    VisionGraph,
    VisionPipeline,
    StreamContext,
)
from spaceteknopolivision.vision.adapters import (
    ResizeLetterboxAdapter,
    ColorConvertAdapter,
    GeometryNormalizeAdapter,
    ModelInferenceAdapter,
    make_adapter_node,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_operator_registry_count():
    reg = OperatorRegistry.instance()
    assert reg.count() == 42


def test_operator_registry_key_algorithms():
    reg = OperatorRegistry.instance()
    spec_at, fn_at = reg.get("stv.cv.adaptive_threshold.v1")
    assert spec_at.op_id == "stv.cv.adaptive_threshold.v1"
    assert spec_at.category == "Filtering"
    assert callable(fn_at)

    spec_ws, fn_ws = reg.get("stv.cv.watershed_segmenter.v1")
    assert spec_ws.op_id == "stv.cv.watershed_segmenter.v1"
    assert callable(fn_ws)

    spec_gc, fn_gc = reg.get("stv.cv.grabcut_segmenter.v1")
    assert spec_gc.op_id == "stv.cv.grabcut_segmenter.v1"

    spec_fb, fn_fb = reg.get("stv.cv.farneback_optical_flow.v1")
    assert spec_fb.op_id == "stv.cv.farneback_optical_flow.v1"


def test_operator_registry_category_filtering():
    reg = OperatorRegistry.instance()
    features = reg.find_by_category("Features")
    assert len(features) >= 5

    geometry = reg.find_by_category("Geometry")
    assert len(geometry) >= 5

    spectral = reg.find_by_category("Spectral")
    assert len(spectral) == 2


def test_operator_registry_not_found():
    reg = OperatorRegistry.instance()
    with pytest.raises(KeyError):
        reg.get("stv.cv.non_existent_op.v1")


def test_vision_pipeline_creation_and_len():
    spec = OpSpec("test.op", 1)
    n1 = Node("node_1", spec, lambda x: x + 1)
    n2 = Node("node_2", spec, lambda x: x * 2)
    pipeline = VisionPipeline([n1, n2])
    assert len(pipeline) == 2


def test_vision_pipeline_duplicate_id_raises():
    spec = OpSpec("test.op", 1)
    n1 = Node("duplicate_id", spec, lambda x: x)
    n2 = Node("duplicate_id", spec, lambda x: x)
    with pytest.raises(ValueError, match="Duplicate node_id"):
        VisionPipeline([n1, n2])


def test_vision_pipeline_execution_single_node():
    spec = OpSpec("test.op", 1)
    n = Node("increment", spec, lambda x: x + 10)
    pipeline = VisionPipeline([n])

    out, trace = pipeline(5, context={"frame_id": 100, "stream_id": 2})
    assert out == 15
    assert trace.frame_id == 100
    assert trace.stream_id == 2
    assert len(trace.node_traces) == 1
    assert trace.node_traces[0].node_id == "increment"
    assert trace.node_traces[0].status == "OK"
    assert trace.node_traces[0].duration_ms >= 0.0


def test_vision_pipeline_linear_execution_chain():
    spec = OpSpec("test.op", 1)
    n1 = Node("add", spec, lambda x: x + 5)
    n2 = Node("multiply", spec, lambda x: x * 3)
    n3 = Node("subtract", spec, lambda x: x - 2)
    pipeline = VisionPipeline([n1, n2, n3])

    # ((10 + 5) * 3) - 2 = 43
    out, trace = pipeline(10)
    assert out == 43
    assert len(trace.node_traces) == 3
    assert trace.total_duration_ms >= 0.0


def test_vision_pipeline_graph_trace_structure():
    spec = OpSpec("test.op", 1)
    pipeline = VisionPipeline([Node("op1", spec, lambda x: x)])
    _, trace = pipeline(1, context={"frame_id": 42, "stream_id": 1, "timestamp_ns": 123456789})
    d = trace.to_dict()
    assert d["frame_id"] == 42
    assert d["stream_id"] == 1
    assert d["timestamp_ns"] == 123456789
    assert d["node_count"] == 1
    assert d["node_traces"][0]["node_id"] == "op1"


def test_vision_pipeline_with_real_cv_ops():
    reg = OperatorRegistry.instance()
    spec_clahe, fn_clahe = reg.get("stv.cv.clahe_radiometry.v1")
    spec_dct, fn_dct = reg.get("stv.cv.dct_engine.v1")

    # Pipeline: CLAHE enhancement -> 2D DCT
    pipeline = VisionPipeline([
        Node("clahe", spec_clahe, fn_clahe),
        Node("dct", spec_dct, fn_dct),
    ])

    img = np.random.randint(50, 200, (64, 64), dtype=np.uint8)
    out, trace = pipeline(img)
    assert out.shape == (64, 64)
    assert np.issubdtype(out.dtype, np.floating)
    assert len(trace.node_traces) == 2
    assert trace.node_traces[0].status == "OK"
    assert trace.node_traces[1].status == "OK"


def test_vision_pipeline_failure_propagation():
    spec = OpSpec("test.op", 1)
    def failing_fn(x):
        raise ValueError("Simulated algorithm failure")

    pipeline = VisionPipeline([
        Node("step1", spec, lambda x: x),
        Node("step2_fail", spec, failing_fn),
        Node("step3", spec, lambda x: x),
    ])

    with pytest.raises(RuntimeError, match="Simulated algorithm failure"):
        pipeline(10)


def test_vision_pipeline_to_and_from_dict():
    reg = OperatorRegistry.instance()
    spec_clahe, fn_clahe = reg.get("stv.cv.clahe_radiometry.v1")
    spec_dct, fn_dct = reg.get("stv.cv.dct_engine.v1")

    p1 = VisionPipeline([
        Node("n_clahe", spec_clahe, fn_clahe),
        Node("n_dct", spec_dct, fn_dct),
    ])

    p_dict = p1.to_dict()
    assert p_dict["node_count"] == 2

    p2 = VisionPipeline.from_dict(p_dict)
    assert len(p2) == 2

    img = np.random.randint(50, 200, (32, 32), dtype=np.uint8)
    out1, _ = p1(img)
    out2, _ = p2(img)
    np.testing.assert_allclose(out1, out2)


def test_vision_engine_build_pipeline_preprocessing():
    engine = VisionEngine()
    pipe = engine.build_pipeline(preset="preprocessing")
    assert len(pipe) == 1
    assert pipe.nodes[0].node_id == "clahe_preprocess"


def test_vision_engine_build_pipeline_spectral():
    engine = VisionEngine()
    pipe = engine.build_pipeline(preset="spectral")
    assert len(pipe) == 2
    assert pipe.nodes[0].node_id == "clahe_preprocess"
    assert pipe.nodes[1].node_id == "dct_spectral"


def test_vision_engine_predict_with_pipeline():
    engine = VisionEngine()
    pipe = engine.build_pipeline(preset="preprocessing")
    dummy_img = np.ones((64, 64, 3), dtype=np.uint8) * 128
    res, trace = engine.predict_with_pipeline(dummy_img, pipeline=pipe)
    assert res.shape == (64, 64, 3)
    assert len(trace.node_traces) == 1
    assert trace.node_traces[0].status == "OK"


# ---------------------------------------------------------------------------
# FAZ 4: DAG Minimal VisionGraph, Cycle Detection, Fallback & Adapters Tests
# ---------------------------------------------------------------------------

def test_vision_graph_dag_branching_and_topological_sort():
    """
    Verifies that a multi-input branching DAG executes correctly in Kahn's
    topological order and routes intermediate tensors properly.
    """
    spec = OpSpec("test.dag.op", 1)

    # Graph structure:
    #      /--> B (\*2) --\
    # A (+10)              +--> D (B + C)
    #      \--> C (\*3) --/
    node_a = Node("node_a", spec, lambda x: x + 10)
    node_b = Node("node_b", spec, lambda x: x * 2, inputs=["node_a"])
    node_c = Node("node_c", spec, lambda x: x * 3, inputs=["node_a"])
    node_d = Node("node_d", spec, lambda inputs: inputs[0] + inputs[1], inputs=["node_b", "node_c"])

    graph = VisionGraph()
    # Insert in reverse order to ensure topological sort is strictly tested
    graph.add_node(node_d).add_node(node_c).add_node(node_b).add_node(node_a)

    topo = graph.topological_sort()
    topo_ids = [n.node_id for n in topo]
    assert topo_ids[0] == "node_a"
    assert topo_ids[-1] == "node_d"

    # Input x = 5:
    # A = 5 + 10 = 15
    # B = 15 * 2 = 30
    # C = 15 * 3 = 45
    # D = 30 + 45 = 75
    out, trace = graph.execute(5)
    assert out == 75
    assert len(trace.node_traces) == 4
    assert [nt.node_id for nt in trace.node_traces] == topo_ids


def test_vision_graph_cycle_detection():
    """
    Verifies that cyclic dependency chains are rejected prior to execution
    with an explicit STVInvalidArgumentError.
    """
    spec = OpSpec("test.cycle.op", 1)
    n1 = Node("n1", spec, lambda x: x, inputs=["n3"])
    n2 = Node("n2", spec, lambda x: x, inputs=["n1"])
    n3 = Node("n3", spec, lambda x: x, inputs=["n2"])

    graph = VisionGraph([n1, n2, n3])
    with pytest.raises(STVInvalidArgumentError, match="Cycle detected"):
        graph.validate()

    with pytest.raises(STVInvalidArgumentError, match="Cycle detected"):
        graph.execute(10)


def test_vision_graph_missing_dependency():
    """
    Verifies that referencing a non-existent predecessor node raises an error.
    """
    spec = OpSpec("test.orphan.op", 1)
    n = Node("orphan", spec, lambda x: x, inputs=["non_existent_node"])
    graph = VisionGraph([n])

    with pytest.raises(STVInvalidArgumentError, match="unknown input dependency"):
        graph.validate()


def test_vision_graph_parameter_validation_and_defaults():
    """
    Verifies parameter schema enforcement, type validation, defaults filling,
    and strict rejection of unexpected parameters.
    """
    spec = OpSpec(
        "test.param.op",
        1,
        parameter_schema={
            "threshold": {"type": float, "default": 0.5},
            "iterations": {"type": int, "required": True},
            "__strict__": True,
        },
    )

    # 1. Missing required parameter
    node_missing = Node("n1", spec, lambda x, **p: x, params={"threshold": 0.8})
    with pytest.raises(STVInvalidArgumentError, match="missing required parameter"):
        node_missing.validate_params()

    # 2. Invalid type
    node_bad_type = Node("n2", spec, lambda x, **p: x, params={"threshold": "bad_float", "iterations": 5})
    with pytest.raises(STVInvalidArgumentError, match="expected type float"):
        node_bad_type.validate_params()

    # 3. Default filled in
    node_valid = Node("n3", spec, lambda x, **p: x, params={"iterations": 10})
    resolved = node_valid.validate_params()
    assert resolved["iterations"] == 10
    assert resolved["threshold"] == 0.5

    # 4. Unexpected parameter in strict mode
    node_extra = Node("n4", spec, lambda x, **p: x, params={"iterations": 1, "rogue_param": 999})
    with pytest.raises(STVInvalidArgumentError, match="received unexpected parameters"):
        node_extra.validate_params()


def test_vision_graph_fallback_execution():
    """
    Verifies that when a primary kernel fails, the graph seamlessly triggers
    the fallback callable, records fallback_reason, and reports success in trace.
    """
    spec = OpSpec("test.fallback.op", 1)

    def failing_primary(x):
        raise RuntimeError("Simulated CUDA kernel error or unsupported device")

    def safe_fallback(x):
        return x * 10

    node = Node(
        "accelerated_node",
        spec,
        fn=failing_primary,
        fallback_fn=safe_fallback,
    )

    graph = VisionGraph([node])
    out, trace = graph.execute(7)

    assert out == 70
    assert len(trace.node_traces) == 1
    nt = trace.node_traces[0]
    assert nt.status == "OK"
    assert nt.used_fallback is True
    assert "Simulated CUDA kernel error" in nt.fallback_reason


def test_vision_graph_stateful_stream_context():
    """
    Verifies that StreamContext manages per-stream video/tracker state across frames
    without global static state.
    """
    stream_ctx = StreamContext(stream_id=55)
    assert stream_ctx.stream_id == 55
    assert not stream_ctx.has_state("tracker_bbox")

    spec = OpSpec("test.tracker.op", 1, state_kind="per_stream")

    def tracker_fn(frame, stream_context=None):
        assert stream_context is not None
        prev_bbox = stream_context.get_state("tracker_bbox", [0, 0, 10, 10])
        # Move bbox by 5 pixels each frame
        next_bbox = [p + 5 for p in prev_bbox]
        stream_context.set_state("tracker_bbox", next_bbox)
        return next_bbox

    node = Node("tracker", spec, tracker_fn)
    graph = VisionGraph([node])

    # Frame 1
    out1, _ = graph.execute(None, context={"stream_context": stream_ctx, "frame_id": 1})
    assert out1 == [5, 5, 15, 15]

    # Frame 2
    out2, _ = graph.execute(None, context={"stream_context": stream_ctx, "frame_id": 2})
    assert out2 == [10, 10, 20, 20]

    # Frame 3
    out3, _ = graph.execute(None, context={"stream_context": stream_ctx, "frame_id": 3})
    assert out3 == [15, 15, 25, 25]

    stream_ctx.reset()
    assert len(stream_ctx) == 0


def test_operator_family_adapters():
    """
    Verifies the 4 canonical operator family adapters:
    1. resize_letterbox (with Faz 1 TransformRecord)
    2. color_convert (RGB to Gray, RGB to Lab)
    3. geometry_normalize (crop and [0, 1] range)
    4. model_inference (STVResult predictions)
    """
    test_img = np.zeros((300, 400, 3), dtype=np.uint8)
    test_img[50:150, 50:150] = [200, 150, 100]

    # 1. ResizeLetterboxAdapter
    ctx = {}
    letterbox_adapter = ResizeLetterboxAdapter(target_size=(640, 640))
    boxed = letterbox_adapter(test_img, context=ctx)
    assert boxed.shape == (640, 640, 3)
    assert "transform_record" in ctx
    rec = ctx["transform_record"]
    assert rec.source_hw == (300, 400)
    assert rec.target_hw == (640, 640)

    # 2. ColorConvertAdapter
    color_adapter = ColorConvertAdapter(mode="rgb_to_gray")
    gray = color_adapter(test_img)
    assert gray.shape == (300, 400)

    # 3. GeometryNormalizeAdapter
    geom_adapter = GeometryNormalizeAdapter(crop_box=(50, 50, 150, 150), normalize_range=(0.0, 1.0))
    cropped_norm = geom_adapter(test_img)
    assert cropped_norm.shape == (100, 100, 3)
    assert 0.0 <= cropped_norm.min() <= cropped_norm.max() <= 1.0

    # 4. ModelInferenceAdapter
    model_adapter = ModelInferenceAdapter(conf_threshold=0.3)
    res = model_adapter(boxed)
    assert "boxes" in res
    assert "scores" in res
    assert res["scores"][0] >= 0.3


def test_vision_graph_json_serialization_roundtrip(tmp_path):
    """
    Verifies that a VisionGraph can be serialized to JSON and recreated bit-accurately.
    """
    reg = OperatorRegistry.instance()
    spec_clahe, fn_clahe = reg.get("stv.cv.clahe_radiometry.v1")
    spec_dct, fn_dct = reg.get("stv.cv.dct_engine.v1")

    n1 = Node("step1_clahe", spec_clahe, fn_clahe)
    n2 = Node("step2_dct", spec_dct, fn_dct, inputs=["step1_clahe"])

    graph = VisionGraph([n1, n2])
    json_path = tmp_path / "test_graph.json"
    json_str = graph.to_json(path=json_path)

    # Reload from JSON file
    reloaded = VisionGraph.from_json(json_path)
    assert len(reloaded) == 2
    assert reloaded.nodes[0].node_id == "step1_clahe"
    assert reloaded.nodes[1].node_id == "step2_dct"
    assert reloaded.nodes[1].inputs == ["step1_clahe"]

    # Re-execution test
    dummy = np.random.randint(50, 200, (64, 64), dtype=np.uint8)
    out1, _ = graph.execute(dummy)
    out2, _ = reloaded.execute(dummy)
    np.testing.assert_allclose(out1, out2)


def test_vision_engine_execute_graph_dag():
    """
    Verifies VisionEngine.build_graph and VisionEngine.execute_graph integration.
    """
    engine = VisionEngine()
    dag = engine.build_graph(preset="multi_branch_analysis")
    assert len(dag) == 3

    dummy = np.zeros((200, 200, 3), dtype=np.uint8)
    res, trace = engine.execute_graph(dag, dummy)
    assert len(trace.node_traces) == 3
    assert trace.node_traces[0].node_id == "letterbox"
    assert trace.total_duration_ms > 0.0


def test_no_sensitive_tensor_leak_in_trace():
    """
    Verifies Rule 8.2: Sensitive tensor data is strictly excluded from telemetry.
    """
    spec = OpSpec("test.safe.telemetry", 1)
    large_secret_tensor = np.random.rand(100, 100).astype(np.float32)

    node = Node("node_secret", spec, lambda x: large_secret_tensor)
    graph = VisionGraph([node])

    out, trace = graph.execute(large_secret_tensor)
    trace_dict = trace.to_dict()

    # Convert entire trace to JSON string and verify no large data dump
    trace_json = json.dumps(trace_dict)
    assert len(trace_json) < 2000  # Strict size bound on metadata trace
    assert "secret" not in trace_json.lower() or "node_secret" in trace_json
    # Only shapes must be present
    nt = trace.node_traces[0]
    assert nt.input_shapes == [(100, 100)]
    assert nt.output_shapes == [(100, 100)]

