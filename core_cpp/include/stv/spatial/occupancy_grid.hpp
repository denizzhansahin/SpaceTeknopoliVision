#pragma once

#include <cstdint>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <span>

namespace stv::spatial {

/**
 * @brief Discrete tri-state classification of a 2D occupancy cell (Planlama-19 Section 8.1 & ADR-0010).
 *
 * Invariant: Unknown space is strictly distinct from Free space (Unknown != Free).
 */
enum class OccupancyState : uint8_t {
    Unknown = 0,
    Free = 1,
    Occupied = 2
};

/**
 * @brief 2.5D surface traversability classification based on elevation and slope.
 */
enum class TraversabilityState : uint8_t {
    Unknown = 0,
    Traversable = 1,
    Obstacle = 2,
    Rough = 3,
    StepBlocked = 4
};

/**
 * @brief Metrics and elevation state stored per 2D/2.5D grid cell.
 */
struct GridCell {
    float log_odds{0.0f};         // Initial 0.0 -> P = 0.5 (Unknown)
    float elevation_mean{0.0f};   // Running mean of Z height in meters
    float elevation_m2{0.0f};     // Welford sum of squared differences for variance
    uint16_t hit_count{0};        // Ray termination obstacle count
    uint16_t pass_count{0};       // Free ray transmission count

    [[nodiscard]] float probability() const noexcept {
        return 1.0f / (1.0f + std::exp(-log_odds));
    }

    [[nodiscard]] float elevation_variance() const noexcept {
        uint32_t total = static_cast<uint32_t>(hit_count) + static_cast<uint32_t>(pass_count);
        return total > 1 ? (elevation_m2 / static_cast<float>(total - 1)) : 0.0f;
    }
};

/**
 * @brief Configuration parameters for 2D/2.5D metric occupancy grid.
 */
struct OccupancyGridConfig {
    float resolution_m{0.05f};          // 5 cm resolution per cell
    int32_t width_cells{400};           // 20 meters at 0.05 m
    int32_t height_cells{400};          // 20 meters at 0.05 m
    float origin_x_m{-10.0f};           // Bottom-left origin X in world frame
    float origin_y_m{-10.0f};           // Bottom-left origin Y in world frame
    float log_odds_free{-0.4f};         // Decrement along ray
    float log_odds_occ{0.85f};          // Increment at obstacle hit
    float log_odds_min{-4.0f};          // Clamping floor (P ~= 0.018)
    float log_odds_max{4.0f};           // Clamping ceiling (P ~= 0.982)
    float prob_free_thresh{0.35f};      // Below this -> Free
    float prob_occ_thresh{0.65f};       // Above this -> Occupied
    float max_slope_rad{0.4363f};       // 25 degrees max traversable slope
    float max_step_height_m{0.15f};     // 15 cm step barrier threshold
};

/**
 * @brief Fast 2D/2.5D Metric Occupancy Grid with zero-heap raycasting inner loop (Planlama-19 Section 8).
 */
class OccupancyGrid2D {
public:
    explicit OccupancyGrid2D(const OccupancyGridConfig& config = OccupancyGridConfig{});

    // Dimensions and bounding box
    [[nodiscard]] int32_t width() const noexcept { return config_.width_cells; }
    [[nodiscard]] int32_t height() const noexcept { return config_.height_cells; }
    [[nodiscard]] float resolution() const noexcept { return config_.resolution_m; }
    [[nodiscard]] float origin_x() const noexcept { return config_.origin_x_m; }
    [[nodiscard]] float origin_y() const noexcept { return config_.origin_y_m; }
    [[nodiscard]] const OccupancyGridConfig& config() const noexcept { return config_; }

    // Coordinate conversions
    [[nodiscard]] bool world_to_grid(float wx, float wy, int32_t& gx, int32_t& gy) const noexcept;
    void grid_to_world(int32_t gx, int32_t gy, float& wx, float& wy) const noexcept;
    [[nodiscard]] bool is_in_bounds(int32_t gx, int32_t gy) const noexcept;

    // Cell accessors
    [[nodiscard]] const GridCell& cell(int32_t gx, int32_t gy) const noexcept;
    [[nodiscard]] GridCell& cell(int32_t gx, int32_t gy) noexcept;
    [[nodiscard]] OccupancyState state(int32_t gx, int32_t gy) const noexcept;
    [[nodiscard]] float probability(int32_t gx, int32_t gy) const noexcept;
    [[nodiscard]] float log_odds(int32_t gx, int32_t gy) const noexcept;

    // Raycasting & updates (Zero-heap allocation in inner loop)
    void update_cell_log_odds(int32_t gx, int32_t gy, float delta_log_odds) noexcept;
    void update_cell_elevation(int32_t gx, int32_t gy, float elevation_z) noexcept;
    void update_ray(float x0, float y0, float x1, float y1, bool hit_obstacle, float confidence = 1.0f) noexcept;

    // Batch integration
    void integrate_scan(
        float sensor_x,
        float sensor_y,
        std::span<const float> ranges_m,
        std::span<const float> angles_rad,
        float max_range_m
    ) noexcept;

    // Traversability analysis
    [[nodiscard]] float calculate_slope_rad(int32_t gx, int32_t gy) const noexcept;
    [[nodiscard]] TraversabilityState traversability(int32_t gx, int32_t gy) const noexcept;

    // Statistics and Evaluation
    void compute_stats(uint32_t& out_unknown, uint32_t& out_free, uint32_t& out_occupied) const noexcept;
    bool compute_iou(
        const OccupancyGrid2D& ground_truth,
        float& out_occupied_iou,
        float& out_free_iou,
        float& out_unknown_preservation_ratio
    ) const noexcept;

    void reset() noexcept;

private:
    OccupancyGridConfig config_;
    std::vector<GridCell> cells_; // Contiguous grid buffer (width * height)
};

} // namespace stv::spatial
