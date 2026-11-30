#include "test_framework.hpp"
#include "stv/spatial/occupancy_grid.hpp"
#include <vector>
#include <cmath>

using namespace stv::spatial;

STV_TEST(SpatialOccupancyPhase9, LogOddsBayesianUpdateAndClipping) {
    OccupancyGridConfig cfg;
    cfg.width_cells = 20;
    cfg.height_cells = 20;
    cfg.resolution_m = 0.1f;
    cfg.origin_x_m = 0.0f;
    cfg.origin_y_m = 0.0f;

    OccupancyGrid2D grid(cfg);

    // Initial state must be completely Unknown (P = 0.5, L = 0.0)
    ASSERT_NEAR(grid.log_odds(5, 5), 0.0f, 1e-5f);
    ASSERT_NEAR(grid.probability(5, 5), 0.5f, 1e-5f);
    ASSERT_TRUE(grid.state(5, 5) == OccupancyState::Unknown);

    // Free updates decrement log-odds
    grid.update_cell_log_odds(5, 5, cfg.log_odds_free);
    ASSERT_TRUE(grid.log_odds(5, 5) < 0.0f);
    ASSERT_TRUE(grid.probability(5, 5) < 0.5f);

    // Accumulate free evidence to saturation
    for (int i = 0; i < 20; ++i) {
        grid.update_cell_log_odds(5, 5, cfg.log_odds_free);
    }
    ASSERT_NEAR(grid.log_odds(5, 5), cfg.log_odds_min, 1e-5f);
    ASSERT_TRUE(grid.probability(5, 5) < cfg.prob_free_thresh);
    ASSERT_TRUE(grid.state(5, 5) == OccupancyState::Free);

    // Accumulate occupied evidence to saturation
    for (int i = 0; i < 30; ++i) {
        grid.update_cell_log_odds(5, 5, cfg.log_odds_occ);
    }
    ASSERT_NEAR(grid.log_odds(5, 5), cfg.log_odds_max, 1e-5f);
    ASSERT_TRUE(grid.probability(5, 5) > cfg.prob_occ_thresh);
    ASSERT_TRUE(grid.state(5, 5) == OccupancyState::Occupied);
}

STV_TEST(SpatialOccupancyPhase9, RaycastingUnknownVsFreeDistinction) {
    OccupancyGridConfig cfg;
    cfg.width_cells = 100;
    cfg.height_cells = 100;
    cfg.resolution_m = 0.05f; // 5 cm
    cfg.origin_x_m = -2.5f;
    cfg.origin_y_m = -2.5f;

    OccupancyGrid2D grid(cfg);

    // Cast horizontal ray from (0.0, 0.0) to (1.0, 0.0) hitting an obstacle twice
    // (Accumulates -0.80 log-odds along the ray, transitioning from Unknown P=0.5 to confirmed Free P < 0.35)
    grid.update_ray(0.0f, 0.0f, 1.0f, 0.0f, /*hit_obstacle=*/true, /*confidence=*/1.0f);
    grid.update_ray(0.0f, 0.0f, 1.0f, 0.0f, /*hit_obstacle=*/true, /*confidence=*/1.0f);

    int32_t gx_origin, gy_origin;
    ASSERT_TRUE(grid.world_to_grid(0.0f, 0.0f, gx_origin, gy_origin));

    int32_t gx_hit, gy_hit;
    ASSERT_TRUE(grid.world_to_grid(1.0f, 0.0f, gx_hit, gy_hit));

    // Intermediate cells along the ray MUST be Free
    int free_count = 0;
    for (int32_t x = gx_origin; x < gx_hit; ++x) {
        ASSERT_TRUE(grid.state(x, gy_origin) == OccupancyState::Free);
        free_count++;
    }
    ASSERT_TRUE(free_count > 10);

    // Endpoint cell MUST be Occupied
    ASSERT_TRUE(grid.state(gx_hit, gy_hit) == OccupancyState::Occupied);

    // Beyond the endpoint: MUST remain strictly Unknown! (Unknown != Free invariant)
    int32_t gx_beyond, gy_beyond;
    ASSERT_TRUE(grid.world_to_grid(1.5f, 0.0f, gx_beyond, gy_beyond));
    ASSERT_TRUE(grid.state(gx_beyond, gy_beyond) == OccupancyState::Unknown);
    ASSERT_NEAR(grid.log_odds(gx_beyond, gy_beyond), 0.0f, 1e-5f);

    // Orthogonal unvisited cells: MUST remain strictly Unknown!
    int32_t gx_ortho, gy_ortho;
    ASSERT_TRUE(grid.world_to_grid(0.5f, 0.5f, gx_ortho, gy_ortho));
    ASSERT_TRUE(grid.state(gx_ortho, gy_ortho) == OccupancyState::Unknown);
}

STV_TEST(SpatialOccupancyPhase9, TraversabilitySlopeAndElevation) {
    OccupancyGridConfig cfg;
    cfg.width_cells = 50;
    cfg.height_cells = 50;
    cfg.resolution_m = 0.1f;
    cfg.origin_x_m = 0.0f;
    cfg.origin_y_m = 0.0f;
    cfg.max_slope_rad = 0.4363f; // ~25 degrees
    cfg.max_step_height_m = 0.15f;

    OccupancyGrid2D grid(cfg);

    // Populate a 5x5 region with flat free floor (z = 0.0)
    for (int y = 10; y <= 15; ++y) {
        for (int x = 10; x <= 15; ++x) {
            grid.update_cell_log_odds(x, y, -2.0f); // Free
            grid.update_cell_elevation(x, y, 0.0f);
        }
    }

    // Flat floor must be Traversable with zero slope
    ASSERT_TRUE(grid.state(12, 12) == OccupancyState::Free);
    ASSERT_NEAR(grid.calculate_slope_rad(12, 12), 0.0f, 1e-4f);
    ASSERT_TRUE(grid.traversability(12, 12) == TraversabilityState::Traversable);

    // Create a step barrier at (20, 20) with neighbor (21, 20) having 0.30m elevation step
    for (int y = 18; y <= 22; ++y) {
        for (int x = 18; x <= 22; ++x) {
            grid.update_cell_log_odds(x, y, -2.0f);
            grid.update_cell_elevation(x, y, (x >= 21) ? 0.30f : 0.0f);
        }
    }
    // At boundary (20, 20), step is 0.30m > max_step_height_m (0.15m) -> StepBlocked
    ASSERT_TRUE(grid.traversability(20, 20) == TraversabilityState::StepBlocked);
}

STV_TEST(SpatialOccupancyPhase9, BatchScanIntegrationAndIoU) {
    OccupancyGridConfig cfg;
    cfg.width_cells = 80;
    cfg.height_cells = 80;
    cfg.resolution_m = 0.1f;
    cfg.origin_x_m = -4.0f;
    cfg.origin_y_m = -4.0f;

    OccupancyGrid2D grid(cfg);

    // Simulate 360-degree laser scan in a square room of radius 2.5 meters
    const size_t num_beams = 360;
    std::vector<float> ranges(num_beams, 2.5f);
    std::vector<float> angles(num_beams);

    for (size_t i = 0; i < num_beams; ++i) {
        angles[i] = static_cast<float>(i) * (2.0f * M_PI / static_cast<float>(num_beams));
    }

    // Repeat 3 scans for reinforcement
    for (int rep = 0; rep < 3; ++rep) {
        grid.integrate_scan(0.0f, 0.0f, ranges, angles, /*max_range=*/5.0f);
    }

    uint32_t unknown = 0, free_cells = 0, occ_cells = 0;
    grid.compute_stats(unknown, free_cells, occ_cells);

    ASSERT_TRUE(free_cells > 500u);
    ASSERT_TRUE(occ_cells > 50u);
    ASSERT_TRUE(unknown > 2000u);

    // Self IoU should be exactly 1.0
    float occ_iou = 0.0f, free_iou = 0.0f, unknown_ratio = 0.0f;
    bool ok = grid.compute_iou(grid, occ_iou, free_iou, unknown_ratio);
    ASSERT_TRUE(ok);
    ASSERT_NEAR(occ_iou, 1.0f, 1e-4f);
    ASSERT_NEAR(free_iou, 1.0f, 1e-4f);
    ASSERT_NEAR(unknown_ratio, 1.0f, 1e-4f);
}
