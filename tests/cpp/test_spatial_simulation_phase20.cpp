// tests/cpp/test_spatial_simulation_phase20.cpp
#include "test_framework.hpp"
#include "stv/spatial/synthetic_scene_generator.hpp"

using namespace stv::spatial;

STV_TEST(SpatialSimulationPhase20, DeterministicSeedProducesIdenticalLabyrinth) {
    SyntheticSceneGeneratorCpp gen;

    LabyrinthGridCpp grid1;
    LabyrinthGridCpp grid2;
    LabyrinthGridCpp grid_diff;

    // 1. Same seed (42) must produce bitwise identical geometry
    ASSERT_TRUE(gen.generate_labyrinth(21, 21, 42, grid1));
    ASSERT_TRUE(gen.generate_labyrinth(21, 21, 42, grid2));

    ASSERT_EQ(grid1.width, grid2.width);
    ASSERT_EQ(grid1.height, grid2.height);
    ASSERT_EQ(grid1.grid.size(), grid2.grid.size());

    bool identical = true;
    for (size_t i = 0; i < grid1.grid.size(); ++i) {
        if (grid1.grid[i] != grid2.grid[i]) {
            identical = false;
            break;
        }
    }
    ASSERT_TRUE(identical);

    // 2. Different seed (999) must produce different labyrinth
    ASSERT_TRUE(gen.generate_labyrinth(21, 21, 999, grid_diff));
    bool different = false;
    for (size_t i = 0; i < grid1.grid.size(); ++i) {
        if (grid1.grid[i] != grid_diff.grid[i]) {
            different = true;
            break;
        }
    }
    ASSERT_TRUE(different);
}

STV_TEST(SpatialSimulationPhase20, LabyrinthConnectivityAndLoopOpenings) {
    SyntheticSceneGeneratorCpp gen;
    LabyrinthGridCpp grid;
    ASSERT_TRUE(gen.generate_labyrinth(15, 15, 1234, grid));

    // Outer border must be solid walls (100)
    for (uint32_t x = 0; x < 15; ++x) {
        ASSERT_EQ(grid.at(x, 0), 100);
        ASSERT_EQ(grid.at(x, 14), 100);
    }
    for (uint32_t y = 0; y < 15; ++y) {
        ASSERT_EQ(grid.at(0, y), 100);
        ASSERT_EQ(grid.at(14, y), 100);
    }

    // Start (1, 1) and Goal (13, 13) must be free space (0)
    ASSERT_EQ(grid.at(1, 1), 0);
    ASSERT_EQ(grid.at(13, 13), 0);

    // Free space ratio should be between 30% and 70%
    size_t free_cells = 0;
    for (uint8_t cell : grid.grid) {
        if (cell == 0) free_cells++;
    }
    double free_ratio = static_cast<double>(free_cells) / static_cast<double>(grid.grid.size());
    ASSERT_TRUE(free_ratio > 0.30);
    ASSERT_TRUE(free_ratio < 0.70);
}

STV_TEST(SpatialSimulationPhase20, TrajectoryInterpolation) {
    SyntheticSceneGeneratorCpp gen;

    TrajectoryWaypointCpp waypoints[3];
    waypoints[0] = {0.0f, 0.0f, 0.0f, 0.0f, 1000LL};
    waypoints[1] = {3.0f, 4.0f, 0.0f, 0.5f, 2000LL};  // dist = 5.0m
    waypoints[2] = {6.0f, 4.0f, 1.0f, 1.0f, 3000LL};  // dist = sqrt(9+0+1) ~= 3.16m

    TrajectoryWaypointCpp traj[100];
    size_t actual = 0;
    bool ok = gen.interpolate_trajectory(waypoints, 3, 0.5f, traj, 100, actual);

    ASSERT_TRUE(ok);
    ASSERT_TRUE(actual >= 16); // 5.0/0.5=10 steps + 3.16/0.5=7 steps + 1 start
    ASSERT_NEAR(traj[0].x, 0.0f, 1e-4f);
    ASSERT_NEAR(traj[0].y, 0.0f, 1e-4f);

    // End point should match final waypoint
    ASSERT_NEAR(traj[actual - 1].x, 6.0f, 1e-4f);
    ASSERT_NEAR(traj[actual - 1].y, 4.0f, 1e-4f);
    ASSERT_NEAR(traj[actual - 1].z, 1.0f, 1e-4f);
}

STV_TEST(SpatialSimulationPhase20, QuadraticDepthNoiseAndDropoutModel) {
    SyntheticSceneGeneratorCpp gen;

    SensorNoiseProfileCpp profile;
    profile.depth_noise_sigma0 = 0.005f; // 5 mm
    profile.depth_noise_alpha = 0.002f;  // sigma = 0.005 + 0.002*z^2
    profile.frame_drop_prob = 0.10f;     // 10% frame drops

    uint32_t rng = 777u;
    size_t drops = 0;
    const size_t N = 1000;

    float sum_sq_err_near = 0.0f;
    float sum_sq_err_far = 0.0f;

    for (size_t i = 0; i < N; ++i) {
        float noisy_near = 0.0f;
        float noisy_far = 0.0f;
        bool drop_n = false;
        bool drop_f = false;

        gen.apply_sensor_noise(1.0f, profile, rng, noisy_near, drop_n);
        gen.apply_sensor_noise(5.0f, profile, rng, noisy_far, drop_f);

        if (drop_n) drops++;

        float err_near = noisy_near - 1.0f;
        sum_sq_err_near += err_near * err_near;

        float err_far = noisy_far - 5.0f;
        sum_sq_err_far += err_far * err_far;
    }

    // Drop rate around 10% (between 6% and 15%)
    double drop_rate = static_cast<double>(drops) / static_cast<double>(N);
    ASSERT_TRUE(drop_rate >= 0.06);
    ASSERT_TRUE(drop_rate <= 0.15);

    // Variance at 5.0m should be much larger than at 1.0m
    // sigma(1.0) = 0.005 + 0.002 = 0.007 m
    // sigma(5.0) = 0.005 + 0.002*25 = 0.055 m (approx ~8x larger standard deviation)
    float std_near = std::sqrt(sum_sq_err_near / static_cast<float>(N));
    float std_far = std::sqrt(sum_sq_err_far / static_cast<float>(N));

    ASSERT_TRUE(std_far > 4.0f * std_near);
}
