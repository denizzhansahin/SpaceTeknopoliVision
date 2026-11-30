// tests/cpp/test_spatial_viewer_phase14.cpp
#include "test_framework.hpp"
#include <vector>
#include <sstream>
#include <cmath>
#include <algorithm>
#include "stv/spatial/scene_exporter.hpp"

using namespace stv::spatial;

STV_TEST(SpatialViewerPhase14, SyntheticModelAxesAndScale) {
    // 1. Validate 1.0 m metric cube
    float side_m = 1.0f;
    int samples = 10;
    auto cube_pts = SyntheticModelGenerator::generate_metric_cube(side_m, samples);

    ASSERT_EQ(cube_pts.size(), 120); // 12 edges * 10 samples

    float min_x = 1e6f, max_x = -1e6f;
    float min_y = 1e6f, max_y = -1e6f;
    float min_z = 1e6f, max_z = -1e6f;

    for (const auto& p : cube_pts) {
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
        min_z = std::min(min_z, p.z);
        max_z = std::max(max_z, p.z);
    }

    ASSERT_NEAR(min_x, 0.0f, 1e-4f);
    ASSERT_NEAR(max_x, 1.0f, 1e-4f);
    ASSERT_NEAR(min_y, 0.0f, 1e-4f);
    ASSERT_NEAR(max_y, 1.0f, 1e-4f);
    ASSERT_NEAR(min_z, 0.0f, 1e-4f);
    ASSERT_NEAR(max_z, 1.0f, 1e-4f);

    // 2. Validate Coordinate Axes Gizmo (X=Red, Y=Green, Z=Blue)
    CoordinateAxisGizmo gizmo{1.0f, 0.1f};
    auto gizmo_pts = gizmo.generate_points();
    ASSERT_TRUE(gizmo_pts.size() > 30);

    bool has_red_x = false;
    bool has_green_y = false;
    bool has_blue_z = false;

    for (const auto& p : gizmo_pts) {
        if (p.r == 255 && p.g == 0 && p.b == 0) {
            has_red_x = true;
            ASSERT_NEAR(p.y, 0.0f, 1e-4f);
            ASSERT_NEAR(p.z, 0.0f, 1e-4f);
        } else if (p.r == 0 && p.g == 255 && p.b == 0) {
            has_green_y = true;
            ASSERT_NEAR(p.x, 0.0f, 1e-4f);
            ASSERT_NEAR(p.z, 0.0f, 1e-4f);
        } else if (p.r == 0 && p.g == 0 && p.b == 255) {
            has_blue_z = true;
            ASSERT_NEAR(p.x, 0.0f, 1e-4f);
            ASSERT_NEAR(p.y, 0.0f, 1e-4f);
        }
    }

    ASSERT_TRUE(has_red_x);
    ASSERT_TRUE(has_green_y);
    ASSERT_TRUE(has_blue_z);
}

STV_TEST(SpatialViewerPhase14, PLYExportAsciiAndBinary) {
    SceneExporter exporter;
    exporter.add_points(SyntheticModelGenerator::generate_metric_cube(0.5f, 5));
    ASSERT_EQ(exporter.size(), 60);

    // ASCII PLY Export
    std::ostringstream oss_ascii;
    SceneExportOptions opt_ascii;
    opt_ascii.binary = false;
    opt_ascii.comment = "STV Phase 14 Unit Test";
    bool ok_ascii = exporter.export_ply(oss_ascii, opt_ascii);
    ASSERT_TRUE(ok_ascii);

    std::string str_ascii = oss_ascii.str();
    ASSERT_TRUE(str_ascii.find("ply\n") == 0);
    ASSERT_TRUE(str_ascii.find("format ascii 1.0\n") != std::string::npos);
    ASSERT_TRUE(str_ascii.find("element vertex 60\n") != std::string::npos);
    ASSERT_TRUE(str_ascii.find("end_header\n") != std::string::npos);

    // Binary PLY Export
    std::ostringstream oss_bin;
    SceneExportOptions opt_bin;
    opt_bin.binary = true;
    bool ok_bin = exporter.export_ply(oss_bin, opt_bin);
    ASSERT_TRUE(ok_bin);

    std::string str_bin = oss_bin.str();
    ASSERT_TRUE(str_bin.find("ply\n") == 0);
    ASSERT_TRUE(str_bin.find("format binary_little_endian 1.0\n") != std::string::npos);
    ASSERT_TRUE(str_bin.find("element vertex 60\n") != std::string::npos);
    ASSERT_TRUE(str_bin.find("end_header\n") != std::string::npos);
}

STV_TEST(SpatialViewerPhase14, BoundedMemoryCapAndDownsampling) {
    SceneExporter exporter;

    // Generate 5000 dense points inside a 0.2m x 0.2m x 0.2m box
    for (int i = 0; i < 5000; ++i) {
        float x = (static_cast<float>(i % 20)) * 0.01f;
        float y = (static_cast<float>((i / 20) % 20)) * 0.01f;
        float z = (static_cast<float>(i / 400)) * 0.01f;
        exporter.add_point(ScenePoint{
            .x = x, .y = y, .z = z,
            .nx = 0.0f, .ny = 0.0f, .nz = 1.0f,
            .r = 100, .g = 150, .b = 200,
            .entity_id = 1, .weight = 1.0f
        });
    }

    ASSERT_EQ(exporter.size(), 5000);

    // Downsample using 0.05m voxel grid
    exporter.downsample(0.05f);
    ASSERT_TRUE(exporter.size() < 100);
    ASSERT_TRUE(exporter.size() > 10);

    // Cap points to max 25
    exporter.cap_points(25);
    ASSERT_EQ(exporter.size(), 25);
}
