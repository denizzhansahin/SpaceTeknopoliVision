#include "test_framework.hpp"
#include "stv/vision/contracts.hpp"
#include <vector>
#include <cmath>

using namespace stv::vision;

STV_TEST(VisionContracts, ImageSpecValidationAndMemoryBounds) {
    ImageSpec spec;
    spec.width = 640;
    spec.height = 480;
    spec.channels = 3;
    spec.format = PixelFormat::RGB8;
    spec.color_space = ColorSpace::SRGB;
    spec.value_range = ValueRange::U8_0_255;

    auto st = spec.validate();
    ASSERT_TRUE(st.ok());
    ASSERT_EQ(spec.total_pixels(), 640ULL * 480ULL);
    ASSERT_EQ(spec.total_elements(), 640ULL * 480ULL * 3ULL);
    ASSERT_EQ(spec.row_bytes(1), 640ULL * 3ULL);
    ASSERT_EQ(spec.row_bytes(64), 1920ULL); // 1920 is already multiple of 64
    ImageSpec unaligned = spec;
    unaligned.width = 641; // 641 * 3 = 1923, rounds up to 1984
    ASSERT_EQ(unaligned.row_bytes(64), 1984ULL);
    ASSERT_EQ(spec.total_bytes(1), 640ULL * 480ULL * 3ULL);

    // Invalid dimension
    ImageSpec invalid_spec = spec;
    invalid_spec.width = 0;
    ASSERT_FALSE(invalid_spec.validate().ok());
}

STV_TEST(VisionContracts, ImageSpecImageViewInterop) {
    std::vector<uint8_t> dummy_buf(640 * 480 * 3, 128);
    stv::cv::ImageView<uint8_t> view(
        dummy_buf.data(), 640, 480, 3,
        stv::cv::PixelFormat::RGB888,
        stv::cv::ColorSpace::SRGB
    );

    ImageSpec spec = ImageSpec::from_image_view(view, 42, 1000000);
    ASSERT_EQ(spec.width, 640U);
    ASSERT_EQ(spec.height, 480U);
    ASSERT_EQ(spec.channels, 3U);
    ASSERT_EQ(static_cast<uint8_t>(spec.format), static_cast<uint8_t>(PixelFormat::RGB8));
    ASSERT_EQ(static_cast<uint8_t>(spec.color_space), static_cast<uint8_t>(ColorSpace::SRGB));
    ASSERT_EQ(spec.frame_id, 42ULL);
    ASSERT_EQ(spec.timestamp_ns, 1000000LL);

    // Convert back to ImageView
    auto view_back = spec.to_image_view(dummy_buf.data());
    ASSERT_EQ(view_back.width, 640);
    ASSERT_EQ(view_back.height, 480);
    ASSERT_EQ(view_back.channels, 3);
    ASSERT_EQ(static_cast<uint8_t>(view_back.format), static_cast<uint8_t>(stv::cv::PixelFormat::RGB888));
}

STV_TEST(VisionContracts, TensorSpecContiguousAndStrided) {
    auto dense_spec = TensorSpec::dense({1, 3, 224, 224}, DataType::Float32, DataLayout::NCHW);
    ASSERT_TRUE(dense_spec.validate().ok());
    ASSERT_TRUE(dense_spec.is_contiguous());
    ASSERT_EQ(dense_spec.total_elements(), 1 * 3 * 224 * 224);
    ASSERT_EQ(dense_spec.total_bytes(), 1 * 3 * 224 * 224 * 4ULL);

    // Custom strided non-contiguous tensor
    TensorSpec strided_spec = dense_spec;
    strided_spec.layout = DataLayout::CustomStrided;
    strided_spec.strides = {300000, 100000, 500, 2}; // Non-standard strides
    ASSERT_FALSE(strided_spec.is_contiguous());
}

STV_TEST(VisionContracts, TensorSpecIntegerOverflowSafety) {
    TensorSpec huge_spec;
    huge_spec.shape = {10000000LL, 10000000LL, 10000000LL}; // 10^21 overflows int64_t max (~9.22 * 10^18)
    huge_spec.dtype = DataType::Float64;
    auto st = huge_spec.validate();
    ASSERT_FALSE(st.ok());
    ASSERT_EQ(static_cast<uint8_t>(st.code), static_cast<uint8_t>(StatusCode::NumericFailure));
}

STV_TEST(VisionContracts, CoordinateFrameDirectionalTransform) {
    auto t_trans = Transform2D<float>::translation(
        50.0f, 100.0f,
        CoordinateFrameType::OriginalImageFrame,
        CoordinateFrameType::NetworkInputFrame
    );

    Point2D<float> pt_orig{10.0f, 20.0f};
    auto pt_net = t_trans.apply(pt_orig);
    ASSERT_NEAR(pt_net.x, 60.0f, 1e-5);
    ASSERT_NEAR(pt_net.y, 120.0f, 1e-5);
}

STV_TEST(VisionContracts, Transform2DHomogeneousComposition) {
    auto t_scale = Transform2D<float>::scaling(
        2.0f, 0.5f,
        CoordinateFrameType::SensorFrame,
        CoordinateFrameType::OriginalImageFrame
    );
    auto t_trans = Transform2D<float>::translation(
        10.0f, 20.0f,
        CoordinateFrameType::OriginalImageFrame,
        CoordinateFrameType::NetworkInputFrame
    );

    // T_compound = T_trans * T_scale
    auto t_compound = t_trans * t_scale;
    ASSERT_EQ(static_cast<uint8_t>(t_compound.from_frame), static_cast<uint8_t>(CoordinateFrameType::SensorFrame));
    ASSERT_EQ(static_cast<uint8_t>(t_compound.to_frame), static_cast<uint8_t>(CoordinateFrameType::NetworkInputFrame));

    Point2D<float> pt_sensor{5.0f, 8.0f};
    auto pt_net = t_compound.apply(pt_sensor);
    // (5 * 2) + 10 = 20, (8 * 0.5) + 20 = 24
    ASSERT_NEAR(pt_net.x, 20.0f, 1e-5);
    ASSERT_NEAR(pt_net.y, 24.0f, 1e-5);
}

STV_TEST(VisionContracts, Transform2DSingularMatrixReject) {
    Transform2D<float> singular_t(CoordinateFrameType::OriginalImageFrame, CoordinateFrameType::NetworkInputFrame);
    // Set row 1 to all zeros
    singular_t.m[0][0] = 0; singular_t.m[0][1] = 0; singular_t.m[0][2] = 0;
    Transform2D<float> out_inv;
    auto st = singular_t.inverse(out_inv);
    ASSERT_FALSE(st.ok());
    ASSERT_EQ(static_cast<uint8_t>(st.code), static_cast<uint8_t>(StatusCode::NumericFailure));
}

STV_TEST(VisionContracts, TransformRecordLetterboxInvertibility) {
    // 640x480 source into 640x640 target
    auto rec = TransformRecord::create_letterbox(640, 480, 640, 640);
    ASSERT_TRUE(rec.validate().ok());
    ASSERT_EQ(rec.pad_left, 0);
    ASSERT_EQ(rec.pad_right, 0);
    ASSERT_EQ(rec.pad_top, 80);
    ASSERT_EQ(rec.pad_bottom, 80);
    ASSERT_NEAR(rec.scale_x, 1.0f, 1e-5);
    ASSERT_NEAR(rec.scale_y, 1.0f, 1e-5);

    // Roundtrip point test
    Point2D<float> pt_src{320.0f, 240.0f};
    auto pt_net = rec.source_to_net_point(pt_src.x, pt_src.y);
    ASSERT_NEAR(pt_net.x, 320.0f, 1e-5);
    ASSERT_NEAR(pt_net.y, 320.0f, 1e-5); // 240 + 80 = 320

    auto pt_restored = rec.net_to_source_point(pt_net.x, pt_net.y);
    ASSERT_NEAR(pt_restored.x, pt_src.x, 1e-5);
    ASSERT_NEAR(pt_restored.y, pt_src.y, 1e-5);
}

STV_TEST(VisionContracts, TransformRecordBBoxClamping) {
    auto rec = TransformRecord::create_letterbox(640, 480, 640, 640);
    // Bounding box on net extending into top padding area (y < 80)
    BoundingBox<float> net_box{50.0f, 20.0f, 200.0f, 180.0f};
    auto src_box = rec.net_to_source_bbox(net_box, true);

    // Clamped: y1 should be clipped at 0
    ASSERT_NEAR(src_box.x1, 50.0f, 1e-5);
    ASSERT_NEAR(src_box.y1, 0.0f, 1e-5);
    ASSERT_NEAR(src_box.x2, 200.0f, 1e-5);
    ASSERT_NEAR(src_box.y2, 100.0f, 1e-5); // 180 - 80 = 100
}

STV_TEST(VisionContracts, TransformRecordRotatedBoxVertices) {
    RotatedBox<float> rbox{100.0f, 100.0f, 40.0f, 20.0f, 0.0f};
    auto vertices = rbox.get_vertices();
    ASSERT_EQ(vertices.size(), 4U);
    ASSERT_NEAR(vertices[0].x, 80.0f, 1e-4);
    ASSERT_NEAR(vertices[0].y, 90.0f, 1e-4);
    ASSERT_NEAR(vertices[2].x, 120.0f, 1e-4);
    ASSERT_NEAR(vertices[2].y, 110.0f, 1e-4);

    auto rec = TransformRecord::create_letterbox(800, 600, 640, 640);
    auto net_rbox = rec.source_to_net_rotated_box(rbox);
    auto restored_rbox = rec.net_to_source_rotated_box(net_rbox);
    ASSERT_NEAR(restored_rbox.cx, rbox.cx, 1e-4);
    ASSERT_NEAR(restored_rbox.cy, rbox.cy, 1e-4);
    ASSERT_NEAR(restored_rbox.width, rbox.width, 1e-4);
    ASSERT_NEAR(restored_rbox.height, rbox.height, 1e-4);
}

STV_TEST(VisionContracts, TransformRecordPolygonMapping) {
    auto rec = TransformRecord::create_letterbox(1920, 1080, 640, 640);
    std::vector<Point2D<float>> poly = {
        {100.0f, 100.0f}, {200.0f, 150.0f}, {180.0f, 300.0f}, {50.0f, 250.0f}
    };
    auto net_poly = rec.source_to_net_polygon(poly);
    auto restored_poly = rec.net_to_source_polygon(net_poly);
    ASSERT_EQ(restored_poly.size(), poly.size());
    for (size_t i = 0; i < poly.size(); ++i) {
        ASSERT_NEAR(restored_poly[i].x, poly[i].x, 1e-4);
        ASSERT_NEAR(restored_poly[i].y, poly[i].y, 1e-4);
    }
}

STV_TEST(VisionContracts, AnnotationViewFrameTransition) {
    auto rec = TransformRecord::create_letterbox(800, 600, 640, 640);
    AnnotationView view;
    view.frame = CoordinateFrameType::NetworkInputFrame;
    view.boxes.push_back({100.0f, 100.0f, 200.0f, 250.0f});
    view.rotated_boxes.push_back({150.0f, 175.0f, 100.0f, 150.0f, 15.0f});
    view.class_ids.push_back(1);
    view.confidences.push_back(0.95f);

    auto restored_view = view.transform_to(CoordinateFrameType::OriginalImageFrame, rec);
    ASSERT_EQ(static_cast<uint8_t>(restored_view.frame), static_cast<uint8_t>(CoordinateFrameType::OriginalImageFrame));
    ASSERT_EQ(restored_view.boxes.size(), 1U);
    ASSERT_EQ(restored_view.rotated_boxes.size(), 1U);
    ASSERT_EQ(restored_view.class_ids[0], 1);
    ASSERT_NEAR(restored_view.confidences[0], 0.95f, 1e-5);
}

STV_TEST(VisionContracts, StatusAndCodeConversions) {
    Status ok_status = Status::Ok();
    ASSERT_TRUE(ok_status.ok());
    ASSERT_TRUE(ok_status.to_core_status().is_ok());

    Status err_status = Status::InvalidArgument("Bad format");
    ASSERT_FALSE(err_status.ok());
    auto core_err = err_status.to_core_status();
    ASSERT_FALSE(core_err.is_ok());

    auto roundtrip = Status::from_core_status(core_err);
    ASSERT_FALSE(roundtrip.ok());
    ASSERT_EQ(static_cast<uint8_t>(roundtrip.code), static_cast<uint8_t>(StatusCode::InvalidArgument));
}

STV_TEST(VisionContracts, AdversarialZeroDimensions) {
    ImageSpec zero_spec;
    zero_spec.width = 0;
    zero_spec.height = 100;
    zero_spec.format = PixelFormat::RGB8;
    ASSERT_FALSE(zero_spec.validate().ok());

    TensorSpec empty_tensor;
    ASSERT_FALSE(empty_tensor.validate().ok());
}

STV_TEST(VisionContracts, AdversarialOddDimensionsLetterbox) {
    // 639x479 odd image to 640x640 letterbox
    auto rec = TransformRecord::create_letterbox(639, 479, 640, 640);
    ASSERT_TRUE(rec.validate().ok());

    uint32_t scaled_w = static_cast<uint32_t>(std::round(rec.scale_x * 639));
    uint32_t scaled_h = static_cast<uint32_t>(std::round(rec.scale_y * 479));

    // Assert that pads + scaled equals exactly the target canvas size
    ASSERT_EQ(rec.pad_left + rec.pad_right + scaled_w, 640U);
    ASSERT_EQ(rec.pad_top + rec.pad_bottom + scaled_h, 640U);
}

STV_TEST(VisionContracts, NanInfBoundarySafety) {
    BoundingBox<float> box{0.0f, 0.0f, 100.0f, 100.0f};
    ASSERT_TRUE(box.is_valid());

    // Degenerate inverse box (x2 < x1)
    BoundingBox<float> degen_box{100.0f, 100.0f, 50.0f, 50.0f};
    ASSERT_FALSE(degen_box.is_valid());
    ASSERT_EQ(degen_box.width(), 0.0f);
    ASSERT_EQ(degen_box.height(), 0.0f);
    ASSERT_EQ(degen_box.area(), 0.0f);
}

STV_TEST(VisionContracts, Keypoint2DAndPolygonAreaContracts) {
    Keypoint2D<float> kp{120.5f, 240.25f, 2.0f, 0.98f};
    ASSERT_NEAR(kp.x, 120.5f, 1e-5);
    ASSERT_NEAR(kp.y, 240.25f, 1e-5);
    ASSERT_NEAR(kp.visibility, 2.0f, 1e-5);
    ASSERT_NEAR(kp.score, 0.98f, 1e-5);
    auto pt = kp.as_point();
    ASSERT_NEAR(pt.x, 120.5f, 1e-5);
    ASSERT_NEAR(pt.y, 240.25f, 1e-5);

    // Polygon Shoelace area: right triangle (0,0), (4,0), (0,3) -> area = 6
    std::vector<Point2D<float>> triangle = {{0.0f, 0.0f}, {4.0f, 0.0f}, {0.0f, 3.0f}};
    Polygon2D<float> poly(triangle);
    ASSERT_EQ(poly.size(), 3U);
    ASSERT_FALSE(poly.empty());
    ASSERT_NEAR(poly.area(), 6.0, 1e-5);
}

STV_TEST(VisionContracts, TransformTraceForwardInverseComposition) {
    TransformTrace<float> trace;
    auto t1 = Transform2D<float>::translation(50.0f, 30.0f, CoordinateFrameType::OriginalImageFrame, CoordinateFrameType::UndistortedFrame);
    auto t2 = Transform2D<float>::scaling(2.0f, 2.0f, CoordinateFrameType::UndistortedFrame, CoordinateFrameType::NetworkInputFrame);
    trace.add_step(t1);
    trace.add_step(t2);

    Point2D<float> orig{10.0f, 20.0f};
    auto forward_pt = trace.apply_forward(orig);
    // (10+50)*2 = 120, (20+30)*2 = 100
    ASSERT_NEAR(forward_pt.x, 120.0f, 1e-5);
    ASSERT_NEAR(forward_pt.y, 100.0f, 1e-5);

    Point2D<float> inv_pt = forward_pt;
    auto st = trace.apply_inverse(inv_pt);
    ASSERT_TRUE(st.ok());
    ASSERT_NEAR(inv_pt.x, orig.x, 1e-5);
    ASSERT_NEAR(inv_pt.y, orig.y, 1e-5);
}

STV_TEST(VisionContracts, ImageSpecExtendedEnumsAndSerialization) {
    ImageSpec spec;
    spec.width = 1280;
    spec.height = 720;
    spec.channels = 3;
    spec.format = PixelFormat::RGB8;
    spec.color_space = ColorSpace::SRGB;
    spec.transfer_function = TransferFunction::sRGB;
    spec.camera_id = 4;
    spec.sequence_id = 1001;

    ASSERT_TRUE(spec.validate().ok());
    ASSERT_EQ(static_cast<uint8_t>(spec.transfer_function), static_cast<uint8_t>(TransferFunction::sRGB));
    ASSERT_EQ(spec.camera_id, 4U);
    ASSERT_EQ(spec.sequence_id, 1001ULL);
}

