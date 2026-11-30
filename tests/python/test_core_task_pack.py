"""SpaceTeknopoliVision - Core Task Pack Verification Suite (Phase 9).

Tests:
1. Detection box decode & standard greedy NMS.
2. Soft-NMS with Gaussian score decay.
3. OBB center (cx, cy, w, h, theta) <-> 4 corners conversion.
4. OBB and Box letterbox coordinate restoration.
5. InstanceMask and SemanticMap container contracts.
6. Sub-pixel Marching Squares contour extraction & RDP simplification.
7. Scanline polygon rasterizer to bitmask & round-trip IoU.
8. Geometry operators integrated as first-class VisionGraph DAG nodes.
9. Cross-language postprocess numerical parity (< 1e-4 px).
10. Model scale/resolution profiles, export smoke, and micro-benchmarks.
"""

import math
import numpy as np
import pytest

from spaceteknopolivision.tasks.benchmarks import run_task_pack_benchmarks
from spaceteknopolivision.tasks.detection import (
    DecodeNMSConfig,
    compute_box_iou_1toN,
    compute_box_iou_matrix,
    decode_boxes,
    non_max_suppression,
)
from spaceteknopolivision.tasks.export import TaskPackExporter
from spaceteknopolivision.tasks.geometry_nodes import (
    ConvexHullOperator,
    EnclosingCircleOperator,
    HuMomentsOperator,
    MinAreaRectOperator,
    make_geometry_node,
)
from spaceteknopolivision.tasks.obb import (
    OrientedBox,
    corners_to_obb,
    obb_to_corners,
    restore_obbs,
)
from spaceteknopolivision.tasks.parity import verify_postprocess_parity
from spaceteknopolivision.tasks.profiles import (
    RESOLUTION_PROFILES,
    ModelScale,
    ResolutionProfile,
    get_resolution_profile,
)
from spaceteknopolivision.tasks.segmentation import (
    InstanceMask,
    SemanticMap,
    compute_boundary_f1,
    compute_shoelace_area,
    mask_to_polygons,
    polygons_to_mask,
    resize_and_threshold_mask,
    simplify_polygon_rdp,
)
from spaceteknopolivision.vision.contracts import TransformRecord
from spaceteknopolivision.vision.graph import VisionGraph
from spaceteknopolivision.vision.transforms import restore_boxes


def test_detection_box_decode_and_greedy_nms():
    """1. Validates box decoding from cxcywh and greedy Non-Maximum Suppression."""
    raw = np.array(
        [
            [100.0, 100.0, 40.0, 60.0],  # Box 0: x1=80, y1=70, x2=120, y2=130
            [102.0, 101.0, 38.0, 58.0],  # Box 1: Highly overlapping Box 0 (IoU > 0.8)
            [300.0, 300.0, 50.0, 50.0],  # Box 2: Distinct box
            [50.0, 50.0, 20.0, 20.0],    # Box 3: Low confidence box
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.75, 0.85, 0.1], dtype=np.float32)
    labels = np.array([0, 0, 1, 0], dtype=np.int64)

    decoded = decode_boxes(raw, format="cxcywh")
    assert decoded.shape == (4, 4)
    np.testing.assert_allclose(decoded[0], [80.0, 70.0, 120.0, 130.0], atol=1e-5)

    # Class-specific NMS
    cfg = DecodeNMSConfig(conf_threshold=0.2, iou_threshold=0.5, agnostic=False)
    kept_b, kept_s, kept_l = non_max_suppression(decoded, scores, labels, cfg)

    # Box 1 should be suppressed by Box 0; Box 3 suppressed by conf_threshold; Box 2 kept
    assert len(kept_b) == 2
    assert kept_l.tolist() == [0, 1]
    np.testing.assert_allclose(kept_s, [0.9, 0.85], atol=1e-5)

    # Class-agnostic NMS with identical overlapping boxes but different classes
    labels_same = np.array([0, 1, 0, 0], dtype=np.int64)
    cfg_agnostic = DecodeNMSConfig(conf_threshold=0.2, iou_threshold=0.5, agnostic=True)
    kept_b_ag, kept_s_ag, _ = non_max_suppression(decoded[:2], scores[:2], labels_same[:2], cfg_agnostic)
    assert len(kept_b_ag) == 1
    assert kept_s_ag[0] == 0.9


def test_detection_soft_nms_gaussian_decay():
    """2. Verifies Soft-NMS with Gaussian score decay."""
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 50.0, 50.0],  # Substantial overlap
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.90], dtype=np.float32)
    labels = np.array([0, 0], dtype=np.int64)

    cfg = DecodeNMSConfig(conf_threshold=0.1, soft_nms=True, soft_nms_sigma=0.5, soft_nms_min_score=0.01)
    kept_b, kept_s, kept_l = non_max_suppression(boxes, scores, labels, cfg)

    assert len(kept_b) == 2
    assert kept_s[0] == pytest.approx(0.95, abs=1e-4)
    # Second score should be decayed (not deleted)
    assert 0.01 < kept_s[1] < 0.90


def test_obb_corners_conversion_and_inversion():
    """3. Verifies OBB (cx, cy, w, h, theta) <-> 4 corners bidirectional round-trip."""
    obb = OrientedBox(cx=100.0, cy=150.0, width=80.0, height=40.0, angle_rad=math.radians(30.0), score=0.92)
    corners = obb_to_corners(obb)

    assert corners.shape == (4, 2)
    # Check width and height of fitted corners
    edge1 = np.linalg.norm(corners[1] - corners[0])
    edge2 = np.linalg.norm(corners[2] - corners[1])
    assert edge1 == pytest.approx(80.0, abs=1e-4)
    assert edge2 == pytest.approx(40.0, abs=1e-4)

    # Invert corners back to OBB
    recovered_obb = corners_to_obb(corners, score=obb.score)
    assert recovered_obb.cx == pytest.approx(obb.cx, abs=1e-4)
    assert recovered_obb.cy == pytest.approx(obb.cy, abs=1e-4)
    assert recovered_obb.width == pytest.approx(obb.width, abs=1e-4)
    assert recovered_obb.height == pytest.approx(obb.height, abs=1e-4)
    assert recovered_obb.angle_rad == pytest.approx(obb.angle_rad, abs=1e-4)


def test_obb_and_box_letterbox_coordinate_restoration():
    """4. Verifies exact letterbox coordinate inversion for both axis-aligned and oriented boxes."""
    orig_shape = (1080, 1920)
    target_shape = (640, 640)
    record = TransformRecord.create_letterbox(orig_shape, target_shape)

    pad_left = float(record.pad_ltrb[0])
    pad_top = float(record.pad_ltrb[1])
    scale_x = float(record.scale_xy[0])
    scale_y = float(record.scale_xy[1])

    # Construct network-space box & OBB
    net_box = np.array([[pad_left + 100.0, pad_top + 50.0, pad_left + 300.0, pad_top + 250.0]], dtype=np.float32)
    restored_boxes = restore_boxes(net_box, record)
    expected_box = np.array([[100.0 / scale_x, 50.0 / scale_y, 300.0 / scale_x, 250.0 / scale_y]], dtype=np.float32)
    np.testing.assert_allclose(restored_boxes, expected_box, atol=1e-4)

    # OBB restoration
    net_obb = OrientedBox(
        cx=pad_left + 200.0,
        cy=pad_top + 150.0,
        width=100.0,
        height=60.0,
        angle_rad=0.25,
    )
    restored_obbs = restore_obbs([net_obb], record)
    assert len(restored_obbs) == 1
    r = restored_obbs[0]
    assert r.cx == pytest.approx(200.0 / scale_x, abs=1e-4)
    assert r.cy == pytest.approx(150.0 / scale_y, abs=1e-4)
    assert r.width == pytest.approx(100.0 / scale_x, abs=1e-4)
    assert r.height == pytest.approx(60.0 / scale_y, abs=1e-4)
    assert r.angle_rad == pytest.approx(0.25, abs=1e-5)


def test_segmentation_instance_and_semantic_contracts():
    """5. Validates InstanceMask and SemanticMap container representations and conversions."""
    # Semantic map: 100x100 with class 1 in top-left, class 2 in bottom-right
    s_map = np.zeros((100, 100), dtype=np.int64)
    s_map[10:30, 10:30] = 1
    s_map[60:80, 60:80] = 2

    semantic = SemanticMap(class_map=s_map)
    assert semantic.height == 100
    assert semantic.width == 100
    assert semantic.unique_classes == [0, 1, 2]

    # Convert to InstanceMask
    inst = semantic.to_instance_masks()
    assert inst.num_instances == 2
    assert inst.height == 100
    assert inst.width == 100
    assert sorted(inst.labels.tolist()) == [1, 2]

    d = inst.to_dict()
    assert d["num_instances"] == 2


def test_subpixel_marching_squares_and_rdp():
    """6. Extracts sub-pixel contour polygons via Marching Squares and applies RDP simplification."""
    mask = np.zeros((120, 120), dtype=np.float32)
    # Draw filled square from (30, 30) to (90, 90)
    mask[30:90, 30:90] = 1.0

    polygons = mask_to_polygons(mask, min_area=50.0, simplify_epsilon=1.5)
    assert len(polygons) >= 1
    poly = polygons[0]
    assert poly.ndim == 2
    assert poly.shape[1] == 2

    # Shoelace area should closely match 60x60 = 3600 px^2
    area = compute_shoelace_area(poly)
    assert 3400.0 < area < 3800.0

    # Test RDP simplification on dense circle contour
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    circle_pts = np.column_stack([50.0 + 30.0 * np.cos(t), 50.0 + 30.0 * np.sin(t)])
    simplified = simplify_polygon_rdp(circle_pts, epsilon=2.0)
    assert len(simplified) < len(circle_pts)
    assert len(simplified) >= 6


def test_scanline_polygon_rasterization_and_iou_parity():
    """7. Validates Scanline polygon rasterizer to bitmask and computes Boundary F1."""
    poly = np.array(
        [
            [20.0, 20.0],
            [80.0, 20.0],
            [80.0, 80.0],
            [20.0, 80.0],
        ],
        dtype=np.float32,
    )
    mask = polygons_to_mask([poly], height=100, width=100)
    assert mask.shape == (100, 100)
    assert mask.dtype == np.uint8

    # Ground truth mask
    gt_mask = np.zeros((100, 100), dtype=np.uint8)
    gt_mask[20:80, 20:80] = 1

    inter = np.sum((mask == 1) & (gt_mask == 1))
    union = np.sum((mask == 1) | (gt_mask == 1))
    iou = inter / union
    assert iou > 0.95

    # Boundary F1 evaluation
    bf1 = compute_boundary_f1(mask, gt_mask, distance_threshold=2.0)
    assert bf1["f1"] > 0.90
    assert bf1["precision"] > 0.90
    assert bf1["recall"] > 0.90


def test_geometry_nodes_in_vision_graph():
    """8. Verifies geometry operators as first-class VisionGraph DAG nodes."""
    # Synthetic rotated rectangle points: 4 corners of rect rotated by 45 degrees
    sq_corners = np.array([[20.0, 10.0], [50.0, 10.0], [50.0, 30.0], [20.0, 30.0]], dtype=np.float32)

    # MinAreaRect
    min_rect_op = MinAreaRectOperator()
    corners = min_rect_op(sq_corners, return_corners=True)
    assert corners.shape == (4, 2)

    # ConvexHull
    hull_op = ConvexHullOperator()
    pts_with_interior = np.vstack([sq_corners, [[30.0, 20.0], [35.0, 15.0]]])
    hull = hull_op(pts_with_interior)
    assert len(hull) == 4

    # HuMoments
    hu_op = HuMomentsOperator()
    hu = hu_op(sq_corners, log_scale=True)
    assert len(hu) == 7
    assert not np.any(np.isnan(hu))

    # EnclosingCircle
    circle_op = EnclosingCircleOperator()
    (cx, cy), r = circle_op(sq_corners)
    assert 30.0 <= cx <= 40.0
    assert 15.0 <= cy <= 25.0
    assert r > 0.0

    # Construct VisionGraph with geometry node
    graph = VisionGraph()
    node = make_geometry_node(
        op_type="convex_hull",
        node_id="hull_node",
        inputs=[],
    )
    graph.add_node(node)
    graph.validate()

    out_hull, trace = graph.execute(pts_with_interior)
    assert len(out_hull) == 4
    assert len(trace.node_traces) == 1
    assert trace.node_traces[0].status == "OK"


def test_postprocess_parity_python_cpp():
    """9. Verifies cross-language postprocess coordinate restoration parity (< 1e-4 px)."""
    report = verify_postprocess_parity("artifacts/verification/postprocess_parity.json")
    assert report["status"] == "PASSED"
    assert report["max_box_difference_pixels"] < 1e-4
    assert report["max_obb_difference_pixels"] < 1e-4
    assert report["max_polygon_difference_pixels"] < 1e-4
    assert report["total_resolution_configurations_verified"] >= 5


def test_profiles_export_smoke_and_benchmarks():
    """10. Tests resolution profiles, model export smoke test, and micro-benchmarks."""
    # Profiles
    p_nano = get_resolution_profile("NANO")
    assert p_nano.target_hw == (320, 320)
    assert p_nano.validate_aspect_ratio((320, 640)) is True
    assert p_nano.validate_aspect_ratio((100, 1000)) is False

    p_xl = get_resolution_profile("EXTRA_LARGE")
    assert p_xl.target_hw == (1280, 1280)
    assert p_xl.pad_to_stride((1270, 1275)) == (1280, 1280)

    assert ModelScale.NANO.depth_mult == pytest.approx(0.33, abs=1e-2)
    assert ModelScale.XLARGE.width_mult == pytest.approx(1.25, abs=1e-2)

    # Export smoke test
    export_rep = TaskPackExporter.run_export_smoke_test("artifacts/verification/model_export_smoke.json")
    assert export_rep["status"] == "PASSED"
    assert export_rep["total_tasks_tested"] == 3

    # Micro-benchmarks
    bench_rep = run_task_pack_benchmarks("artifacts/verification/task_pack_benchmarks.json")
    assert bench_rep["status"] == "PASSED"
    assert "standard_640x640" in bench_rep["benchmark_profiles"]
    assert "large_1280x1280" in bench_rep["benchmark_profiles"]

    s640 = bench_rep["benchmark_profiles"]["standard_640x640"]
    assert s640["greedy_nms_1000_boxes"]["p50_ms"] > 0.0
    assert s640["greedy_nms_1000_boxes"]["fps"] > 0.0
