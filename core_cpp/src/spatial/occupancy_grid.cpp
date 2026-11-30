#include "stv/spatial/occupancy_grid.hpp"

#include <cmath>
#include <algorithm>
#include <cstdlib>

namespace stv::spatial {

OccupancyGrid2D::OccupancyGrid2D(const OccupancyGridConfig& config)
    : config_(config),
      cells_(static_cast<size_t>(config.width_cells * config.height_cells)) {}

bool OccupancyGrid2D::world_to_grid(float wx, float wy, int32_t& gx, int32_t& gy) const noexcept {
    float fx = (wx - config_.origin_x_m) / config_.resolution_m;
    float fy = (wy - config_.origin_y_m) / config_.resolution_m;
    gx = static_cast<int32_t>(std::floor(fx));
    gy = static_cast<int32_t>(std::floor(fy));
    return is_in_bounds(gx, gy);
}

void OccupancyGrid2D::grid_to_world(int32_t gx, int32_t gy, float& wx, float& wy) const noexcept {
    wx = config_.origin_x_m + (static_cast<float>(gx) + 0.5f) * config_.resolution_m;
    wy = config_.origin_y_m + (static_cast<float>(gy) + 0.5f) * config_.resolution_m;
}

bool OccupancyGrid2D::is_in_bounds(int32_t gx, int32_t gy) const noexcept {
    return gx >= 0 && gx < config_.width_cells && gy >= 0 && gy < config_.height_cells;
}

const GridCell& OccupancyGrid2D::cell(int32_t gx, int32_t gy) const noexcept {
    size_t idx = static_cast<size_t>(gy * config_.width_cells + gx);
    return cells_[idx];
}

GridCell& OccupancyGrid2D::cell(int32_t gx, int32_t gy) noexcept {
    size_t idx = static_cast<size_t>(gy * config_.width_cells + gx);
    return cells_[idx];
}

OccupancyState OccupancyGrid2D::state(int32_t gx, int32_t gy) const noexcept {
    if (!is_in_bounds(gx, gy)) {
        return OccupancyState::Unknown;
    }
    float p = cell(gx, gy).probability();
    if (p < config_.prob_free_thresh) {
        return OccupancyState::Free;
    }
    if (p > config_.prob_occ_thresh) {
        return OccupancyState::Occupied;
    }
    return OccupancyState::Unknown;
}

float OccupancyGrid2D::probability(int32_t gx, int32_t gy) const noexcept {
    if (!is_in_bounds(gx, gy)) {
        return 0.5f;
    }
    return cell(gx, gy).probability();
}

float OccupancyGrid2D::log_odds(int32_t gx, int32_t gy) const noexcept {
    if (!is_in_bounds(gx, gy)) {
        return 0.0f;
    }
    return cell(gx, gy).log_odds;
}

void OccupancyGrid2D::update_cell_log_odds(int32_t gx, int32_t gy, float delta_log_odds) noexcept {
    if (!is_in_bounds(gx, gy)) {
        return;
    }
    GridCell& c = cell(gx, gy);
    float updated = c.log_odds + delta_log_odds;
    c.log_odds = std::clamp(updated, config_.log_odds_min, config_.log_odds_max);
}

void OccupancyGrid2D::update_cell_elevation(int32_t gx, int32_t gy, float elevation_z) noexcept {
    if (!is_in_bounds(gx, gy)) {
        return;
    }
    GridCell& c = cell(gx, gy);
    uint32_t count = static_cast<uint32_t>(c.hit_count) + static_cast<uint32_t>(c.pass_count);
    if (count <= 1) {
        c.elevation_mean = elevation_z;
        c.elevation_m2 = 0.0f;
    } else {
        float delta = elevation_z - c.elevation_mean;
        c.elevation_mean += delta / static_cast<float>(count);
        float delta2 = elevation_z - c.elevation_mean;
        c.elevation_m2 += delta * delta2;
    }
}

void OccupancyGrid2D::update_ray(
    float x0, float y0,
    float x1, float y1,
    bool hit_obstacle,
    float confidence
) noexcept {
    int32_t gx0 = 0, gy0 = 0;
    int32_t gx1 = 0, gy1 = 0;

    // Convert world endpoints to grid
    float fx0 = (x0 - config_.origin_x_m) / config_.resolution_m;
    float fy0 = (y0 - config_.origin_y_m) / config_.resolution_m;
    float fx1 = (x1 - config_.origin_x_m) / config_.resolution_m;
    float fy1 = (y1 - config_.origin_y_m) / config_.resolution_m;

    gx0 = static_cast<int32_t>(std::floor(fx0));
    gy0 = static_cast<int32_t>(std::floor(fy0));
    gx1 = static_cast<int32_t>(std::floor(fx1));
    gy1 = static_cast<int32_t>(std::floor(fy1));

    float delta_free = config_.log_odds_free * confidence;
    float delta_occ = config_.log_odds_occ * confidence;

    // Bresenham 2D line algorithm (zero heap allocation)
    int32_t dx = std::abs(gx1 - gx0);
    int32_t dy = std::abs(gy1 - gy0);
    int32_t sx = (gx0 < gx1) ? 1 : -1;
    int32_t sy = (gy0 < gy1) ? 1 : -1;
    int32_t err = dx - dy;

    int32_t curr_x = gx0;
    int32_t curr_y = gy0;

    while (curr_x != gx1 || curr_y != gy1) {
        if (is_in_bounds(curr_x, curr_y)) {
            update_cell_log_odds(curr_x, curr_y, delta_free);
            cell(curr_x, curr_y).pass_count++;
        }

        int32_t e2 = 2 * err;
        if (e2 > -dy) {
            err -= dy;
            curr_x += sx;
        }
        if (e2 < dx) {
            err += dx;
            curr_y += sy;
        }
    }

    // Endpoint update
    if (hit_obstacle && is_in_bounds(gx1, gy1)) {
        update_cell_log_odds(gx1, gy1, delta_occ);
        cell(gx1, gy1).hit_count++;
    } else if (!hit_obstacle && is_in_bounds(gx1, gy1)) {
        update_cell_log_odds(gx1, gy1, delta_free);
        cell(gx1, gy1).pass_count++;
    }
}

void OccupancyGrid2D::integrate_scan(
    float sensor_x,
    float sensor_y,
    std::span<const float> ranges_m,
    std::span<const float> angles_rad,
    float max_range_m
) noexcept {
    size_t count = std::min(ranges_m.size(), angles_rad.size());
    for (size_t i = 0; i < count; ++i) {
        float r = ranges_m[i];
        float theta = angles_rad[i];

        if (std::isnan(r) || r <= 0.05f) {
            continue;
        }

        bool hit = (r < max_range_m);
        float actual_r = hit ? r : max_range_m;

        float target_x = sensor_x + actual_r * std::cos(theta);
        float target_y = sensor_y + actual_r * std::sin(theta);

        update_ray(sensor_x, sensor_y, target_x, target_y, hit, 1.0f);
    }
}

float OccupancyGrid2D::calculate_slope_rad(int32_t gx, int32_t gy) const noexcept {
    if (!is_in_bounds(gx - 1, gy) || !is_in_bounds(gx + 1, gy) ||
        !is_in_bounds(gx, gy - 1) || !is_in_bounds(gx, gy + 1)) {
        return 0.0f;
    }

    float z_left = cell(gx - 1, gy).elevation_mean;
    float z_right = cell(gx + 1, gy).elevation_mean;
    float z_down = cell(gx, gy - 1).elevation_mean;
    float z_up = cell(gx, gy + 1).elevation_mean;

    float dz_dx = (z_right - z_left) / (2.0f * config_.resolution_m);
    float dz_dy = (z_up - z_down) / (2.0f * config_.resolution_m);

    return std::atan(std::sqrt(dz_dx * dz_dx + dz_dy * dz_dy));
}

TraversabilityState OccupancyGrid2D::traversability(int32_t gx, int32_t gy) const noexcept {
    OccupancyState occ = state(gx, gy);
    if (occ == OccupancyState::Occupied) {
        return TraversabilityState::Obstacle;
    }
    if (occ == OccupancyState::Unknown) {
        return TraversabilityState::Unknown;
    }

    // Check step height barriers against immediate 4-neighbors
    float z_curr = cell(gx, gy).elevation_mean;
    const std::array<std::pair<int32_t, int32_t>, 4> neighbors = {{{gx + 1, gy}, {gx - 1, gy}, {gx, gy + 1}, {gx, gy - 1}}};

    for (const auto& [nx, ny] : neighbors) {
        if (is_in_bounds(nx, ny) && state(nx, ny) == OccupancyState::Free) {
            float z_n = cell(nx, ny).elevation_mean;
            if (std::abs(z_curr - z_n) > config_.max_step_height_m) {
                return TraversabilityState::StepBlocked;
            }
        }
    }

    float s = calculate_slope_rad(gx, gy);
    if (s > config_.max_slope_rad) {
        return TraversabilityState::Obstacle;
    }
    if (s > config_.max_slope_rad * 0.6f) {
        return TraversabilityState::Rough;
    }

    return TraversabilityState::Traversable;
}

void OccupancyGrid2D::compute_stats(uint32_t& out_unknown, uint32_t& out_free, uint32_t& out_occupied) const noexcept {
    out_unknown = 0;
    out_free = 0;
    out_occupied = 0;

    for (const auto& c : cells_) {
        float p = c.probability();
        if (p < config_.prob_free_thresh) {
            out_free++;
        } else if (p > config_.prob_occ_thresh) {
            out_occupied++;
        } else {
            out_unknown++;
        }
    }
}

bool OccupancyGrid2D::compute_iou(
    const OccupancyGrid2D& gt,
    float& out_occupied_iou,
    float& out_free_iou,
    float& out_unknown_preservation_ratio
) const noexcept {
    if (width() != gt.width() || height() != gt.height()) {
        return false;
    }

    uint32_t occ_intersect = 0, occ_union = 0;
    uint32_t free_intersect = 0, free_union = 0;
    uint32_t gt_unknown_count = 0, preserved_unknown_count = 0;

    for (int32_t y = 0; y < height(); ++y) {
        for (int32_t x = 0; x < width(); ++x) {
            OccupancyState s_est = state(x, y);
            OccupancyState s_gt = gt.state(x, y);

            // Occupied IoU
            bool est_occ = (s_est == OccupancyState::Occupied);
            bool gt_occ = (s_gt == OccupancyState::Occupied);
            if (est_occ && gt_occ) occ_intersect++;
            if (est_occ || gt_occ) occ_union++;

            // Free IoU
            bool est_free = (s_est == OccupancyState::Free);
            bool gt_free = (s_gt == OccupancyState::Free);
            if (est_free && gt_free) free_intersect++;
            if (est_free || gt_free) free_union++;

            // Unknown preservation (unknown != free invariant)
            if (s_gt == OccupancyState::Unknown) {
                gt_unknown_count++;
                if (s_est == OccupancyState::Unknown) {
                    preserved_unknown_count++;
                }
            }
        }
    }

    out_occupied_iou = (occ_union > 0) ? (static_cast<float>(occ_intersect) / static_cast<float>(occ_union)) : 1.0f;
    out_free_iou = (free_union > 0) ? (static_cast<float>(free_intersect) / static_cast<float>(free_union)) : 1.0f;
    out_unknown_preservation_ratio = (gt_unknown_count > 0)
        ? (static_cast<float>(preserved_unknown_count) / static_cast<float>(gt_unknown_count))
        : 1.0f;

    return true;
}

void OccupancyGrid2D::reset() noexcept {
    for (auto& c : cells_) {
        c = GridCell{};
    }
}

} // namespace stv::spatial
