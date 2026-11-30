#include "test_framework.hpp"
#include <stv/imaging/polygon_rasterizer.hpp>
#include <stv/imaging/contour_extractor.hpp>
#include <cmath>
#include <vector>
#include <iostream>

using namespace stv::imaging::geom;

STV_TEST(Geometry, ShoelaceFormulaArea) {
    // 100x100 square
    std::vector<Point2f> square = {
        {10.0f, 10.0f},
        {110.0f, 10.0f},
        {110.0f, 110.0f},
        {10.0f, 110.0f}
    };
    float area = compute_polygon_area(square);
    ASSERT_NEAR(area, 10000.0f, 1e-4f);

    // Triangle with base 60, height 40 -> area = 0.5 * 60 * 40 = 1200
    std::vector<Point2f> triangle = {
        {20.0f, 20.0f},
        {80.0f, 20.0f},
        {50.0f, 60.0f}
    };
    float tri_area = compute_polygon_area(triangle);
    ASSERT_NEAR(tri_area, 1200.0f, 1e-4f);
}

STV_TEST(Geometry, ScanlineRasterization) {
    constexpr int mask_w = 200;
    constexpr int mask_h = 200;
    std::vector<uint8_t> mask(mask_w * mask_h, 0);

    // Rasterize a 100x100 square from (50, 50) to (150, 150)
    std::vector<Point2f> square = {
        {50.0f, 50.0f},
        {150.0f, 50.0f},
        {150.0f, 150.0f},
        {50.0f, 150.0f}
    };

    rasterize_polygon_scanline(
        square.data(),
        static_cast<int32_t>(square.size()),
        mask.data(),
        mask_w,
        mask_h,
        255
    );

    int pixel_count = 0;
    for (int y = 0; y < mask_h; ++y) {
        for (int x = 0; x < mask_w; ++x) {
            if (mask[y * mask_w + x] == 255) {
                pixel_count++;
                ASSERT_TRUE(x >= 50 && x < 150);
                ASSERT_TRUE(y >= 50 && y < 150);
            }
        }
    }

    ASSERT_EQ(pixel_count, 100 * 100);
}

STV_TEST(Geometry, MarchingSquaresAndRDPSimplification) {
    constexpr int mask_w = 200;
    constexpr int mask_h = 200;
    std::vector<float> prob_map(mask_w * mask_h, 0.0f);

    // Fill an 80x80 block with probability 1.0
    for (int y = 40; y < 120; ++y) {
        for (int x = 40; x < 120; ++x) {
            prob_map[y * mask_w + x] = 1.0f;
        }
    }

    // Extract subpixel contours (threshold 0.5)
    auto contours = extract_subpixel_contours_marching_squares(
        prob_map.data(),
        mask_w,
        mask_h,
        0.5f
    );
    ASSERT_FALSE(contours.empty());

    // The raw contour has many points along the boundary
    size_t raw_pts = contours[0].size();
    ASSERT_TRUE(raw_pts > 20);

    // Simplify with RDP (epsilon = 1.5 pixels)
    auto simplified = simplify_polygon_rdp(contours[0], 1.5f);
    
    // An 80x80 box simplifies to 4 or 5 vertices (including closed endpoint)
    ASSERT_TRUE(simplified.size() >= 4 && simplified.size() <= 6);

    float simplified_area = compute_polygon_area(simplified);
    // Area of 80x80 block is 6400
    ASSERT_NEAR(simplified_area, 6400.0f, 150.0f);
}

STV_TEST(Geometry, RoundTripIoUQualityGate) {
    // Quality Gate 3: Polygon -> Rasterize -> Marching Squares + RDP -> Re-rasterize has IoU > 0.995
    constexpr int mask_w = 300;
    constexpr int mask_h = 300;
    std::vector<uint8_t> mask1(mask_w * mask_h, 0);
    std::vector<uint8_t> mask2(mask_w * mask_h, 0);

    // Define a non-axis-aligned polygon (regular octagon)
    std::vector<Point2f> original_poly = {
        {100.0f, 50.0f},
        {180.0f, 50.0f},
        {230.0f, 100.0f},
        {230.0f, 180.0f},
        {180.0f, 230.0f},
        {100.0f, 230.0f},
        {50.0f, 180.0f},
        {50.0f, 100.0f}
    };

    // 1. Rasterize original polygon to mask1
    rasterize_polygon_scanline(
        original_poly.data(),
        static_cast<int32_t>(original_poly.size()),
        mask1.data(),
        mask_w,
        mask_h,
        255
    );

    // Convert mask1 to float prob_map
    std::vector<float> prob_map(mask_w * mask_h, 0.0f);
    for (int i = 0; i < mask_w * mask_h; ++i) {
        prob_map[i] = (mask1[i] == 255) ? 1.0f : 0.0f;
    }

    // 2. Extract contour using Marching Squares
    auto contours = extract_subpixel_contours_marching_squares(
        prob_map.data(),
        mask_w,
        mask_h,
        0.5f
    );
    ASSERT_FALSE(contours.empty());

    // 3. Simplify with RDP (epsilon = 1.0)
    auto simplified = simplify_polygon_rdp(contours[0], 1.0f);

    // 4. Re-rasterize simplified polygon to mask2
    rasterize_polygon_scanline(
        simplified.data(),
        static_cast<int32_t>(simplified.size()),
        mask2.data(),
        mask_w,
        mask_h,
        255
    );

    // 5. Compute Intersection over Union (IoU)
    int intersection_count = 0;
    int union_count = 0;

    for (int i = 0; i < mask_w * mask_h; ++i) {
        bool m1 = (mask1[i] == 255);
        bool m2 = (mask2[i] == 255);

        if (m1 && m2) intersection_count++;
        if (m1 || m2) union_count++;
    }

    ASSERT_TRUE(union_count > 0);
    double iou = static_cast<double>(intersection_count) / static_cast<double>(union_count);

    std::cout << "\n      [Quality Gate 3 Result] Geometry Roundtrip IoU: " 
              << (iou * 100.0) << "% (Target: > 99.5%)\n";

    // Strict Quality Gate: IoU must be > 0.995 (99.5%)
    ASSERT_TRUE(iou >= 0.995);
}
