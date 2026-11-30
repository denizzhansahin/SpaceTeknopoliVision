#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <cmath>

namespace stv::spatial {

enum class SceneTopologyTypeCpp : uint8_t {
    LABYRINTH = 0,
    APARTMENT = 1,
    CORRIDOR_LOOP = 2
};

struct LabyrinthGridCpp {
    uint32_t width{0};
    uint32_t height{0};
    float cell_size_m{0.2f};
    std::vector<uint8_t> grid; // 0 = free space, 100 = occupied wall

    uint8_t at(uint32_t x, uint32_t y) const noexcept {
        if (x >= width || y >= height) return 100;
        return grid[y * width + x];
    }

    void set(uint32_t x, uint32_t y, uint8_t val) noexcept {
        if (x < width && y < height) {
            grid[y * width + x] = val;
        }
    }
};

struct TrajectoryWaypointCpp {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float yaw_rad{0.0f};
    int64_t stamp_ns{0};
};

struct SensorNoiseProfileCpp {
    float depth_noise_sigma0{0.005f}; // base sigma (m)
    float depth_noise_alpha{0.002f};  // quadratic depth coefficient (m^-1)
    float timestamp_jitter_ms{2.0f};  // temporal jitter (ms)
    float frame_drop_prob{0.05f};     // probability of dropped sensor frame [0, 1]
};

class SyntheticSceneGeneratorCpp {
public:
    SyntheticSceneGeneratorCpp() = default;

    /**
     * @brief Procedurally generates a deterministic grid-based labyrinth.
     * Guaranteed: Same seed produces bitwise identical grid geometry.
     */
    bool generate_labyrinth(
        uint32_t width,
        uint32_t height,
        uint32_t seed,
        LabyrinthGridCpp& out_grid) const;

    /**
     * @brief Linearly interpolates a smooth continuous trajectory between key waypoints.
     */
    bool interpolate_trajectory(
        const TrajectoryWaypointCpp* waypoints,
        size_t count,
        float step_size_m,
        TrajectoryWaypointCpp* out_traj,
        size_t max_out,
        size_t& actual_out) const;

    /**
     * @brief Applies realistic sensor noise: quadratic depth uncertainty and dropout.
     * sigma(z) = sigma0 + alpha * z^2
     */
    bool apply_sensor_noise(
        float true_depth,
        const SensorNoiseProfileCpp& profile,
        uint32_t& rng_state,
        float& noisy_depth,
        bool& drop_frame) const;
};

} // namespace stv::spatial
