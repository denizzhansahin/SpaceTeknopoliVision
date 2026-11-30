// core_cpp/include/stv/spatial/scene_exporter.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <optional>
#include "stv/vision/contracts/spatial_contracts.hpp"

namespace stv::spatial {

/**
 * @brief Representation of a single point in the unified 3D world scene.
 * Conforms to Planlama-19 Section 14.4 & Section 24 Faz 14.
 */
struct ScenePoint {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float nx{0.0f};
    float ny{0.0f};
    float nz{1.0f};
    uint8_t r{200};
    uint8_t g{200};
    uint8_t b{200};
    uint32_t entity_id{0};  // 0 = background/map/trajectory, >0 = entity ID
    float weight{1.0f};

    [[nodiscard]] stv::vision::Point3D<float> position() const noexcept {
        return {x, y, z};
    }

    [[nodiscard]] stv::vision::Point3D<float> normal() const noexcept {
        return {nx, ny, nz};
    }
};

/**
 * @brief Synthetic coordinate axes gizmo (X=Red, Y=Green, Z=Blue) in metric space.
 */
struct CoordinateAxisGizmo {
    float length_m{1.0f};
    float step_m{0.05f};

    [[nodiscard]] std::vector<ScenePoint> generate_points() const {
        std::vector<ScenePoint> points;
        int steps = std::max(2, static_cast<int>(length_m / step_m));

        // X-axis (Red)
        for (int i = 0; i <= steps; ++i) {
            float val = (length_m * static_cast<float>(i)) / static_cast<float>(steps);
            points.push_back(ScenePoint{
                .x = val, .y = 0.0f, .z = 0.0f,
                .nx = 1.0f, .ny = 0.0f, .nz = 0.0f,
                .r = 255, .g = 0, .b = 0,
                .entity_id = 0, .weight = 1.0f
            });
        }
        // Y-axis (Green)
        for (int i = 0; i <= steps; ++i) {
            float val = (length_m * static_cast<float>(i)) / static_cast<float>(steps);
            points.push_back(ScenePoint{
                .x = 0.0f, .y = val, .z = 0.0f,
                .nx = 0.0f, .ny = 1.0f, .nz = 0.0f,
                .r = 0, .g = 255, .b = 0,
                .entity_id = 0, .weight = 1.0f
            });
        }
        // Z-axis (Blue)
        for (int i = 0; i <= steps; ++i) {
            float val = (length_m * static_cast<float>(i)) / static_cast<float>(steps);
            points.push_back(ScenePoint{
                .x = 0.0f, .y = 0.0f, .z = val,
                .nx = 0.0f, .ny = 0.0f, .nz = 1.0f,
                .r = 0, .g = 0, .b = 255,
                .entity_id = 0, .weight = 1.0f
            });
        }
        return points;
    }
};

/**
 * @brief Synthetic metric cube model for scale and coordinate convention validation.
 */
struct SyntheticModelGenerator {
    /**
     * @brief Generates a synthetic axis-aligned cube with known metric bounds.
     * @param side_length_m Side length in meters.
     * @param samples_per_edge Number of sample points per edge.
     */
    static std::vector<ScenePoint> generate_metric_cube(float side_length_m = 1.0f, int samples_per_edge = 10) {
        std::vector<ScenePoint> points;
        if (samples_per_edge < 2) samples_per_edge = 2;

        auto add_segment = [&](float x0, float y0, float z0, float x1, float y1, float z1) {
            for (int i = 0; i < samples_per_edge; ++i) {
                float t = static_cast<float>(i) / static_cast<float>(samples_per_edge - 1);
                points.push_back(ScenePoint{
                    .x = x0 + t * (x1 - x0),
                    .y = y0 + t * (y1 - y0),
                    .z = z0 + t * (z1 - z0),
                    .nx = 0.0f, .ny = 0.0f, .nz = 1.0f,
                    .r = 220, .g = 220, .b = 220,
                    .entity_id = 0, .weight = 1.0f
                });
            }
        };

        float s = side_length_m;
        // Bottom 4 edges (z = 0)
        add_segment(0, 0, 0, s, 0, 0);
        add_segment(s, 0, 0, s, s, 0);
        add_segment(s, s, 0, 0, s, 0);
        add_segment(0, s, 0, 0, 0, 0);

        // Top 4 edges (z = s)
        add_segment(0, 0, s, s, 0, s);
        add_segment(s, 0, s, s, s, s);
        add_segment(s, s, s, 0, s, s);
        add_segment(0, s, s, 0, 0, s);

        // 4 Vertical pillars
        add_segment(0, 0, 0, 0, 0, s);
        add_segment(s, 0, 0, s, 0, s);
        add_segment(s, s, 0, s, s, s);
        add_segment(0, s, 0, 0, s, s);

        return points;
    }
};

/**
 * @brief Configuration and limits for scene PLY export.
 */
struct SceneExportOptions {
    bool binary{false};
    bool include_normals{true};
    bool include_colors{true};
    size_t max_points{500000};  // Bounded memory cap (SPAT-T024)
    float downsample_voxel_m{0.0f};  // 0.0f means no downsampling
    std::string comment{"STV 3D World Scene Export (Phase 14)"};
};

/**
 * @brief Zero-heap friendly unified 3D scene exporter.
 */
class SceneExporter {
public:
    SceneExporter() = default;

    void add_point(const ScenePoint& pt) {
        points_.push_back(pt);
    }

    void add_points(const std::vector<ScenePoint>& pts) {
        points_.insert(points_.end(), pts.begin(), pts.end());
    }

    [[nodiscard]] size_t size() const noexcept {
        return points_.size();
    }

    [[nodiscard]] const std::vector<ScenePoint>& points() const noexcept {
        return points_;
    }

    void clear() noexcept {
        points_.clear();
    }

    /**
     * @brief Enforces bounded memory by downsampling using a spatial voxel grid.
     */
    void downsample(float voxel_size_m);

    /**
     * @brief Hard caps total points to avoid unbounded renderer/memory growth.
     */
    void cap_points(size_t max_points);

    /**
     * @brief Exports scene to Stanford PLY format in ASCII or Binary Little-Endian.
     */
    bool export_ply(std::ostream& os, const SceneExportOptions& options = {}) const;

    /**
     * @brief Exports scene directly to a file on disk.
     */
    bool export_ply_file(const std::string& filepath, const SceneExportOptions& options = {}) const;

private:
    std::vector<ScenePoint> points_;
};

} // namespace stv::spatial
