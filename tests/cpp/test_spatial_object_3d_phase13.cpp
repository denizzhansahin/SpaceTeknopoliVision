// tests/cpp/test_spatial_object_3d_phase13.cpp
#include "test_framework.hpp"
#include <vector>
#include <cmath>
#include "stv/memory/object_3d_memory.hpp"
#include "stv/geometry3d/camera_intrinsics.hpp"

using namespace stv::memory;
using namespace stv::vision;
using namespace stv::geometry3d;

STV_TEST(SpatialObject3DPhase13, DeprojectMaskedPointsObjectCentric) {
    Object3DMemory mem(Object3DMemoryConfig{0.005f, 50.0f, 0.1f, 10.0f, 0.15f});

    PinholeIntrinsics K(500.0f, 500.0f, 320.0f, 240.0f);

    size_t w = 640;
    size_t h = 480;
    std::vector<float> depth(w * h, 0.0f);
    std::vector<uint8_t> mask(w * h, 0);

    // Create 20x20 mask centered at (320, 240) with depth 2.0 meters
    for (size_t y = 230; y < 250; ++y) {
        for (size_t x = 310; x < 330; ++x) {
            depth[y * w + x] = 2.0f;
            mask[y * w + x] = 255;
        }
    }

    // Object is at t_C_O = (0, 0, 2.0), identity rotation
    std::array<double, 9> R = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    std::array<double, 3> t = {0.0, 0.0, 2.0};

    auto points = mem.deproject_masked_depth_to_object(depth.data(), mask.data(), w, h, K, R, t);

    ASSERT_EQ(points.size(), 400); // 20 x 20

    // In object frame, center should be near (0, 0, 0)
    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    for (const auto& p : points) {
        sum_x += p.x;
        sum_y += p.y;
        sum_z += p.z;
    }
    float mean_x = sum_x / 400.0f;
    float mean_y = sum_y / 400.0f;
    float mean_z = sum_z / 400.0f;

    ASSERT_NEAR(mean_x, 0.0f, 0.01f);
    ASSERT_NEAR(mean_y, 0.0f, 0.01f);
    ASSERT_NEAR(mean_z, 0.0f, 0.01f);
}

STV_TEST(SpatialObject3DPhase13, UncertaintyWeightedVoxelFusion) {
    Object3DMemory mem(Object3DMemoryConfig{0.01f, 50.0f, 0.1f, 10.0f, 0.15f});

    std::vector<Point3D<float>> pts1 = {
        {0.00f, 0.00f, 0.00f},
        {0.05f, 0.00f, 0.00f},
        {0.00f, 0.05f, 0.00f}
    };
    std::vector<std::array<uint8_t, 3>> colors = {
        {255, 0, 0},
        {0, 255, 0},
        {0, 0, 255}
    };

    // First observation: high weight
    mem.fuse_points(pts1, colors, 1.0f, 0.0f, 0.2f);
    ASSERT_EQ(mem.surfel_count(), 3);

    auto surfels = mem.get_surfels();
    ASSERT_NEAR(surfels[0].x, 0.0f, 1e-4f);
    ASSERT_EQ(surfels[0].observation_count, 1);
    ASSERT_NEAR(surfels[0].weight, 1.0f, 1e-4f);

    // Second observation: shift within voxel (0.004 < voxel_size 0.01) with weight w = 0.5
    std::vector<Point3D<float>> pts2 = {
        {0.004f, 0.00f, 0.00f}, // shift within same voxel
        {0.05f, 0.00f, 0.00f},
        {0.00f, 0.05f, 0.00f}
    };
    mem.fuse_points(pts2, colors, 0.5f, 0.1f, 0.2f);
    ASSERT_EQ(mem.surfel_count(), 3);

    auto updated = mem.get_surfels();
    // New coordinate: (1.0 * 0.0 + 0.5 * 0.004) / 1.5 = 0.002 / 1.5 = ~0.001333
    ASSERT_NEAR(updated[0].x, 0.001333f, 1e-4f);
    ASSERT_EQ(updated[0].observation_count, 2);
    ASSERT_NEAR(updated[0].weight, 1.5f, 1e-4f);
}

STV_TEST(SpatialObject3DPhase13, ViewpointCoverageAndHemisphereBinning) {
    ViewpointCoverageTracker tracker;
    ASSERT_NEAR(tracker.coverage_score(), 0.0f, 1e-5f);

    // 4 viewpoints in 4 different azimuth quadrants (positive elevation)
    tracker.record_viewpoint(0.0f, 0.5f);
    tracker.record_viewpoint(1.57f, 0.5f);
    tracker.record_viewpoint(3.14f, 0.5f);
    tracker.record_viewpoint(4.71f, 0.5f);

    // 4 out of 16 bins occupied
    ASSERT_NEAR(tracker.coverage_score(), 4.0f / 16.0f, 1e-5f);
    ASSERT_EQ(tracker.total_observations(), 4);

    // Repeat same viewpoints: coverage doesn't change, count increases
    tracker.record_viewpoint(0.0f, 0.5f);
    ASSERT_NEAR(tracker.coverage_score(), 4.0f / 16.0f, 1e-5f);
    ASSERT_EQ(tracker.total_observations(), 5);

    // Fill all 8 azimuth sectors for both upper and lower elevation tiers
    for (int el = -1; el <= 1; el += 2) {
        float el_rad = (el < 0) ? -0.5f : 0.5f;
        for (int az = 0; az < 8; ++az) {
            float az_rad = static_cast<float>(az) * (2.0f * 3.14159f / 8.0f) + 0.1f;
            tracker.record_viewpoint(az_rad, el_rad);
        }
    }

    ASSERT_NEAR(tracker.coverage_score(), 1.0f, 1e-5f);
}

STV_TEST(SpatialObject3DPhase13, MovingObjectPoseInvariance) {
    // Planlama-19: Moving objects are not fused across stale world poses.
    // Object-centric geometry remains invariant when object moves.
    Object3DMemory mem(Object3DMemoryConfig{0.01f, 50.0f, 0.1f, 10.0f, 0.15f});

    PinholeIntrinsics K(500.0f, 500.0f, 320.0f, 240.0f);
    size_t w = 640;
    size_t h = 480;

    // Epoch 1: Object at (0, 0, 2.0)
    std::vector<float> depth1(w * h, 0.0f);
    std::vector<uint8_t> mask1(w * h, 0);
    for (size_t y = 235; y < 245; ++y) {
        for (size_t x = 315; x < 325; ++x) {
            depth1[y * w + x] = 2.0f;
            mask1[y * w + x] = 255;
        }
    }
    std::array<double, 9> R = {1,0,0, 0,1,0, 0,0,1};
    std::array<double, 3> t1 = {0.0, 0.0, 2.0};

    auto pts_epoch1 = mem.deproject_masked_depth_to_object(depth1.data(), mask1.data(), w, h, K, R, t1);
    mem.fuse_points(pts_epoch1, {}, 1.0f, 0.0f, 0.0f);
    auto centroid1 = mem.centroid();

    // Epoch 2: Object has moved to (1.5, 0.5, 3.0)
    std::vector<float> depth2(w * h, 0.0f);
    std::vector<uint8_t> mask2(w * h, 0);
    for (size_t y = 318; y < 328; ++y) {
        for (size_t x = 565; x < 575; ++x) {
            depth2[y * w + x] = 3.0f;
            mask2[y * w + x] = 255;
        }
    }
    std::array<double, 3> t2 = {1.5, 0.5, 3.0};

    auto pts_epoch2 = mem.deproject_masked_depth_to_object(depth2.data(), mask2.data(), w, h, K, R, t2);
    mem.fuse_points(pts_epoch2, {}, 1.0f, 0.5f, 0.0f);
    auto centroid2 = mem.centroid();

    // In object-centric coordinates, centroid is STILL at origin (within voxel resolution)
    // Local shape is preserved without smearing or doubling!
    ASSERT_NEAR(centroid1.x, centroid2.x, 0.02f);
    ASSERT_NEAR(centroid1.y, centroid2.y, 0.02f);
    ASSERT_NEAR(centroid1.z, centroid2.z, 0.02f);
}
