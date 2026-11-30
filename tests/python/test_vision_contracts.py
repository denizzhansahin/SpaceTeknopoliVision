"""SpaceTeknopoliVision - Unit Tests for Universal Vision Contracts (Phase X1).

Tests ImageSpec, TensorSpec, CoordinateFrame, TransformRecord,
letterboxing, and coordinate restorations.
"""

import math
import numpy as np
import pytest

from spaceteknopolivision.vision.contracts import (
    ColorSpace,
    CoordinateOrigin,
    DataLayout,
    DataType,
    DeviceType,
    ImageSpec,
    MemoryKind,
    Ownership,
    PixelFormat,
    QuantizationSpec,
    Status,
    StatusCode,
    TensorSpec,
    TransformRecord,
    ValueRange,
    bytes_per_pixel,
    channels_for_format,
    element_size,
)
from spaceteknopolivision.vision.coordinate_frames import (
    BoundingBox,
    CoordinateFrameType,
    FrameTransformer,
    Point2D,
    RotatedBox,
)
from spaceteknopolivision.vision.transforms import (
    letterbox_image,
    restore_boxes,
    restore_mask,
    restore_polygons,
    restore_rotated_boxes,
)


def test_image_spec_creation_and_validation():
    spec = ImageSpec(
        width=1920,
        height=1080,
        channels=3,
        format=PixelFormat.RGB8,
        color_space=ColorSpace.SRGB,
        value_range=ValueRange.U8_0_255,
        frame_id=101,
        timestamp_ns=1690000000,
    )
    st = spec.validate()
    assert st.ok
    assert spec.total_pixels == 1920 * 1080
    assert spec.total_elements == 1920 * 1080 * 3

    # Invalid width
    bad_spec = ImageSpec(width=0, height=100, format=PixelFormat.RGB8)
    assert not bad_spec.validate().ok

    # Channel mismatch
    bad_ch = ImageSpec(width=100, height=100, channels=1, format=PixelFormat.RGB8)
    assert not bad_ch.validate().ok


def test_image_spec_row_and_total_bytes():
    spec = ImageSpec(width=640, height=480, channels=3, format=PixelFormat.RGB8)
    assert spec.row_bytes(alignment=1) == 640 * 3  # 1920
    assert spec.row_bytes(alignment=64) == 1920    # 1920 is already multiple of 64 (30 * 64)
    # Test unaligned width 641: 641 * 3 = 1923, rounds up to 1984
    spec_unaligned = ImageSpec(width=641, height=480, channels=3, format=PixelFormat.RGB8)
    assert spec_unaligned.row_bytes(alignment=64) == 1984
    assert spec.total_bytes(alignment=1) == 640 * 480 * 3


def test_image_spec_dict_serialization():
    spec = ImageSpec(
        width=800,
        height=600,
        channels=1,
        format=PixelFormat.GRAY8,
        color_space=ColorSpace.GRAY,
        value_range=ValueRange.U8_0_255,
        frame_id=5,
    )
    d = spec.to_dict()
    assert d["width"] == 800
    assert d["format"] == "GRAY8"
    recreated = ImageSpec.from_dict(d)
    assert recreated == spec


def test_tensor_spec_dense_creation():
    ts = TensorSpec.dense((1, 3, 224, 224), dtype=DataType.FLOAT32, layout=DataLayout.NCHW)
    assert ts.validate().ok
    assert ts.is_contiguous()
    assert ts.total_elements == 1 * 3 * 224 * 224
    assert ts.total_bytes == 1 * 3 * 224 * 224 * 4
    assert ts.strides == (3 * 224 * 224, 224 * 224, 224, 1)


def test_tensor_spec_non_contiguous():
    ts = TensorSpec(
        shape=(10, 10),
        strides=(50, 2),
        dtype=DataType.FLOAT32,
        layout=DataLayout.CUSTOM_STRIDED,
    )
    assert not ts.is_contiguous()


def test_tensor_spec_quantization_spec():
    q = QuantizationSpec(scale=0.0078125, zero_point=128, axis=-1, is_quantized=True)
    ts = TensorSpec.dense((1, 64, 56, 56), dtype=DataType.INT8)
    ts_quant = TensorSpec(
        shape=ts.shape,
        strides=ts.strides,
        dtype=DataType.INT8,
        quantization=q,
    )
    assert ts_quant.quantization.is_quantized
    assert ts_quant.quantization.zero_point == 128


def test_tensor_spec_dict_serialization():
    ts = TensorSpec.dense((2, 16), dtype=DataType.INT32)
    d = ts.to_dict()
    assert d["shape"] == [2, 16]
    assert d["dtype"] == "INT32"
    recreated = TensorSpec.from_dict(d)
    assert recreated.shape == ts.shape
    assert recreated.dtype == ts.dtype


def test_coordinate_frame_types():
    assert CoordinateFrameType.SENSOR_FRAME.value == "SensorFrame"
    assert CoordinateFrameType.ORIGINAL_IMAGE_FRAME.value == "OriginalImageFrame"
    assert CoordinateFrameType.NETWORK_INPUT_FRAME.value == "NetworkInputFrame"


def test_point2d_operations():
    p1 = Point2D(10.0, 20.0)
    p2 = Point2D(5.0, 8.0)
    p3 = p1 + p2
    assert p3.x == 15.0 and p3.y == 28.0
    p4 = p1 * 2.0
    assert p4.x == 20.0 and p4.y == 40.0
    assert abs(p1.distance_to(Point2D(10.0, 25.0)) - 5.0) < 1e-6


def test_bounding_box_operations():
    box = BoundingBox(10.0, 20.0, 50.0, 80.0)
    assert box.width == 40.0
    assert box.height == 60.0
    assert box.area == 2400.0
    assert box.center == Point2D(30.0, 50.0)
    assert box.is_valid

    # Clipping
    clipped = BoundingBox(-5.0, 10.0, 105.0, 95.0).clip(0.0, 0.0, 100.0, 100.0)
    assert clipped.x1 == 0.0
    assert clipped.x2 == 100.0


def test_rotated_box_vertices():
    rbox = RotatedBox(cx=100.0, cy=100.0, width=40.0, height=20.0, angle_deg=0.0)
    verts = rbox.get_vertices()
    assert len(verts) == 4
    assert abs(verts[0].x - 80.0) < 1e-4 and abs(verts[0].y - 90.0) < 1e-4
    assert abs(verts[2].x - 120.0) < 1e-4 and abs(verts[2].y - 110.0) < 1e-4


def test_frame_transformer_translation():
    t = FrameTransformer.translation(
        tx=50.0, ty=100.0,
        from_frame=CoordinateFrameType.ORIGINAL_IMAGE_FRAME,
        to_frame=CoordinateFrameType.NETWORK_INPUT_FRAME,
    )
    pt = Point2D(10.0, 20.0)
    res = t.apply_point(pt)
    assert abs(res.x - 60.0) < 1e-6
    assert abs(res.y - 120.0) < 1e-6


def test_frame_transformer_scaling():
    t = FrameTransformer.scaling(
        sx=2.0, sy=0.5,
        from_frame=CoordinateFrameType.SENSOR_FRAME,
        to_frame=CoordinateFrameType.UNDISTORTED_FRAME,
    )
    pt = Point2D(10.0, 20.0)
    res = t.apply_point(pt)
    assert abs(res.x - 20.0) < 1e-6
    assert abs(res.y - 10.0) < 1e-6


def test_frame_transformer_composition():
    t1 = FrameTransformer.scaling(
        sx=2.0, sy=2.0,
        from_frame=CoordinateFrameType.SENSOR_FRAME,
        to_frame=CoordinateFrameType.ORIGINAL_IMAGE_FRAME,
    )
    t2 = FrameTransformer.translation(
        tx=10.0, ty=15.0,
        from_frame=CoordinateFrameType.ORIGINAL_IMAGE_FRAME,
        to_frame=CoordinateFrameType.NETWORK_INPUT_FRAME,
    )
    t_comp = t2 @ t1
    assert t_comp.from_frame == CoordinateFrameType.SENSOR_FRAME
    assert t_comp.to_frame == CoordinateFrameType.NETWORK_INPUT_FRAME

    pt = Point2D(5.0, 5.0)
    res = t_comp.apply_point(pt)
    # (5 * 2) + 10 = 20, (5 * 2) + 15 = 25
    assert abs(res.x - 20.0) < 1e-6
    assert abs(res.y - 25.0) < 1e-6

    # Mismatch check
    t_bad = FrameTransformer.identity(CoordinateFrameType.ROI_FRAME, CoordinateFrameType.WORLD_FRAME)
    with pytest.raises(ValueError):
        _ = t2 @ t_bad


def test_frame_transformer_inverse():
    t = FrameTransformer.translation(
        tx=30.0, ty=-40.0,
        from_frame=CoordinateFrameType.ORIGINAL_IMAGE_FRAME,
        to_frame=CoordinateFrameType.NETWORK_INPUT_FRAME,
    )
    t_inv = t.inverse()
    assert t_inv.from_frame == CoordinateFrameType.NETWORK_INPUT_FRAME
    assert t_inv.to_frame == CoordinateFrameType.ORIGINAL_IMAGE_FRAME

    pt = Point2D(100.0, 100.0)
    net_pt = t.apply_point(pt)
    restored = t_inv.apply_point(net_pt)
    assert abs(restored.x - pt.x) < 1e-6
    assert abs(restored.y - pt.y) < 1e-6

    # Singular matrix
    zero_mat = np.zeros((3, 3))
    t_sing = FrameTransformer(CoordinateFrameType.ORIGINAL_IMAGE_FRAME, CoordinateFrameType.NETWORK_INPUT_FRAME, zero_mat)
    with pytest.raises(ValueError):
        t_sing.inverse()


def test_letterbox_image_grayscale():
    img = np.ones((480, 640), dtype=np.uint8) * 200
    canvas, record = letterbox_image(img, target_size=(640, 640), fill_value=114)
    assert canvas.shape == (640, 640)
    assert record.pad_ltrb == (0, 80, 0, 80)
    assert record.scale_xy == (1.0, 1.0)
    # Check padding color
    assert canvas[0, 0] == 114
    # Check image content
    assert canvas[320, 320] == 200


def test_letterbox_image_rgb():
    img = np.ones((1080, 1920, 3), dtype=np.uint8) * 150
    canvas, record = letterbox_image(img, target_size=(640, 640), fill_value=114)
    assert canvas.shape == (640, 640, 3)
    assert record.pad_ltrb[1] == 140  # top padding
    assert record.pad_ltrb[3] == 140  # bottom padding


def test_restore_boxes_numpy_and_objects():
    rec = TransformRecord.create_letterbox((480, 640), (640, 640))
    # Test numpy array restoration
    boxes_np = np.array([
        [100.0, 180.0, 200.0, 280.0],
    ])
    restored_np = restore_boxes(boxes_np, rec, clip=True)
    # 180 - 80 = 100, 280 - 80 = 200
    assert abs(restored_np[0, 0] - 100.0) < 1e-5
    assert abs(restored_np[0, 1] - 100.0) < 1e-5

    # Test BoundingBox object restoration
    bbox_obj = BoundingBox(100.0, 180.0, 200.0, 280.0)
    restored_objs = restore_boxes([bbox_obj], rec, clip=True)
    assert abs(restored_objs[0].x1 - 100.0) < 1e-5
    assert abs(restored_objs[0].y1 - 100.0) < 1e-5


def test_restore_rotated_boxes():
    rec = TransformRecord.create_letterbox((600, 800), (640, 640))
    rbox = RotatedBox(cx=320.0, cy=320.0, width=100.0, height=50.0, angle_deg=25.0)
    restored = restore_rotated_boxes([rbox], rec)[0]
    rx, ry = rec.net_to_source_xy(320.0, 320.0)
    assert abs(restored.cx - rx) < 1e-5
    assert abs(restored.cy - ry) < 1e-5
    assert abs(restored.angle_deg - 25.0) < 1e-5


def test_restore_mask_binary():
    rec = TransformRecord.create_letterbox((400, 400), (640, 640))
    net_mask = np.zeros((640, 640), dtype=bool)
    # Place a target region inside the scaled portion
    top, left = rec.pad_ltrb[1], rec.pad_ltrb[0]
    scaled_h = 640 - 2 * top
    scaled_w = 640 - 2 * left
    net_mask[top : top + scaled_h, left : left + scaled_w] = True

    restored_mask = restore_mask(net_mask, rec)
    assert restored_mask.shape == (400, 400)
    assert restored_mask.all()


def test_canonical_contracts_root_exports():
    import spaceteknopolivision as stv
    assert hasattr(stv, "ImageSpec")
    assert hasattr(stv, "TensorSpec")
    assert hasattr(stv, "TransformRecord")
    assert hasattr(stv, "CoordinateFrameType")
    assert hasattr(stv, "BoundingBox")
    assert hasattr(stv, "RotatedBox")
    assert hasattr(stv, "Point2D")
    assert hasattr(stv, "Keypoint2D")
    assert hasattr(stv, "Polygon2D")
    assert hasattr(stv, "TransformTrace")

    from spaceteknopolivision import contracts
    assert contracts.ImageSpec is stv.ImageSpec
    assert contracts.TensorSpec is stv.TensorSpec
    assert contracts.TransformRecord is stv.TransformRecord


def test_keypoint_and_polygon_contracts_python():
    import spaceteknopolivision as stv
    kp = stv.Keypoint2D(x=150.0, y=250.0, visibility=2.0, score=0.99)
    assert kp.x == 150.0
    assert kp.y == 250.0
    assert kp.as_point.x == 150.0

    # Right triangle (0,0), (6,0), (0,4) -> area = 12
    tri = [stv.Point2D(0.0, 0.0), stv.Point2D(6.0, 0.0), stv.Point2D(0.0, 4.0)]
    poly = stv.Polygon2D(vertices=tri)
    assert poly.size == 3
    assert not poly.is_empty
    assert abs(poly.area - 12.0) < 1e-5


def test_transform_trace_python():
    import spaceteknopolivision as stv
    trace = stv.TransformTrace()
    t1 = stv.contracts.FrameTransformer.translation(
        tx=40.0, ty=20.0,
        from_frame=stv.CoordinateFrameType.ORIGINAL_IMAGE_FRAME,
        to_frame=stv.CoordinateFrameType.UNDISTORTED_FRAME
    )
    t2 = stv.contracts.FrameTransformer.scaling(
        sx=2.0, sy=2.0,
        from_frame=stv.CoordinateFrameType.UNDISTORTED_FRAME,
        to_frame=stv.CoordinateFrameType.NETWORK_INPUT_FRAME
    )
    trace.add_step(t1)
    trace.add_step(t2)

    pt = stv.Point2D(10.0, 15.0)
    fwd = trace.apply_forward(pt)
    # (10+40)*2 = 100, (15+20)*2 = 70
    assert abs(fwd.x - 100.0) < 1e-5
    assert abs(fwd.y - 70.0) < 1e-5

    inv = trace.apply_inverse(fwd)
    assert abs(inv.x - pt.x) < 1e-5
    assert abs(inv.y - pt.y) < 1e-5


def test_odd_dimensions_golden_roundtrip():
    import spaceteknopolivision as stv
    # 639x479 odd image to 640x640 letterbox
    rec = stv.TransformRecord.create_letterbox((479, 639), (640, 640))
    assert rec.validate().ok

    # Test point round-trip
    orig_pt = (250.0, 180.0)
    net_x, net_y = rec.source_to_net_xy(orig_pt[0], orig_pt[1])
    restored_x, restored_y = rec.net_to_source_xy(net_x, net_y)
    assert abs(restored_x - orig_pt[0]) < 1e-4
    assert abs(restored_y - orig_pt[1]) < 1e-4

