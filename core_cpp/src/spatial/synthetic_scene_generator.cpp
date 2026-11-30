#include "stv/spatial/synthetic_scene_generator.hpp"
#include <cmath>
#include <algorithm>

namespace stv::spatial {

static inline float next_uniform_float(uint32_t& state) noexcept {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
}

bool SyntheticSceneGeneratorCpp::generate_labyrinth(
    uint32_t width,
    uint32_t height,
    uint32_t seed,
    LabyrinthGridCpp& out_grid) const {
    if (width < 5 || height < 5) {
        return false;
    }

    out_grid.width = width;
    out_grid.height = height;
    out_grid.cell_size_m = 0.2f;
    out_grid.grid.assign(static_cast<size_t>(width) * height, 100); // Initialize as solid walls

    uint32_t rng = (seed != 0) ? seed : 1337u;

    // Carve corridors at odd coordinates
    for (uint32_t y = 1; y < height - 1; y += 2) {
        for (uint32_t x = 1; x < width - 1; x += 2) {
            out_grid.set(x, y, 0); // Open room / junction cell

            // Carve horizontal or vertical passage
            float r = next_uniform_float(rng);
            if (r < 0.5f && x + 1 < width - 1) {
                out_grid.set(x + 1, y, 0); // East corridor
            } else if (y + 1 < height - 1) {
                out_grid.set(x, y + 1, 0); // South corridor
            }
        }
    }

    // Add extra loop closure passages to create realistic multiconnected loops
    for (uint32_t y = 2; y < height - 2; y += 2) {
        for (uint32_t x = 2; x < width - 2; x += 2) {
            if (next_uniform_float(rng) < 0.25f) {
                out_grid.set(x, y, 0); // Loop opening
            }
        }
    }

    // Guarantee clear start and goal areas
    out_grid.set(1, 1, 0);
    out_grid.set(1, 2, 0);
    out_grid.set(2, 1, 0);

    out_grid.set(width - 2, height - 2, 0);
    out_grid.set(width - 3, height - 2, 0);
    out_grid.set(width - 2, height - 3, 0);

    return true;
}

bool SyntheticSceneGeneratorCpp::interpolate_trajectory(
    const TrajectoryWaypointCpp* waypoints,
    size_t count,
    float step_size_m,
    TrajectoryWaypointCpp* out_traj,
    size_t max_out,
    size_t& actual_out) const {
    if (!waypoints || count < 2 || step_size_m <= 0.0f || !out_traj || max_out == 0) {
        actual_out = 0;
        return false;
    }

    actual_out = 0;
    out_traj[actual_out++] = waypoints[0];

    for (size_t i = 0; i < count - 1; ++i) {
        const auto& w1 = waypoints[i];
        const auto& w2 = waypoints[i + 1];

        float dx = w2.x - w1.x;
        float dy = w2.y - w1.y;
        float dz = w2.z - w1.z;
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

        int steps = static_cast<int>(std::ceil(dist / step_size_m));
        if (steps < 1) steps = 1;

        int64_t dt = w2.stamp_ns - w1.stamp_ns;
        float dyaw = w2.yaw_rad - w1.yaw_rad;

        for (int s = 1; s <= steps; ++s) {
            if (actual_out >= max_out) {
                return true;
            }
            float alpha = static_cast<float>(s) / static_cast<float>(steps);
            TrajectoryWaypointCpp pt;
            pt.x = w1.x + alpha * dx;
            pt.y = w1.y + alpha * dy;
            pt.z = w1.z + alpha * dz;
            pt.yaw_rad = w1.yaw_rad + alpha * dyaw;
            pt.stamp_ns = w1.stamp_ns + static_cast<int64_t>(alpha * static_cast<float>(dt));

            out_traj[actual_out++] = pt;
        }
    }

    return true;
}

bool SyntheticSceneGeneratorCpp::apply_sensor_noise(
    float true_depth,
    const SensorNoiseProfileCpp& profile,
    uint32_t& rng_state,
    float& noisy_depth,
    bool& drop_frame) const {
    float u_drop = next_uniform_float(rng_state);
    drop_frame = (u_drop < profile.frame_drop_prob);

    // Quadratic depth uncertainty model: sigma = sigma0 + alpha * z^2
    float sigma = profile.depth_noise_sigma0 + profile.depth_noise_alpha * (true_depth * true_depth);

    // Box-Muller transform for Gaussian noise
    float u1 = std::max(1e-7f, next_uniform_float(rng_state));
    float u2 = next_uniform_float(rng_state);
    float z0 = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);

    noisy_depth = true_depth + z0 * sigma;
    if (noisy_depth < 0.05f) {
        noisy_depth = 0.05f;
    }

    return true;
}

} // namespace stv::spatial
