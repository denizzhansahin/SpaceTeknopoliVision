// core_cpp/include/stv/memory/object_3d_memory.hpp
#pragma once

#include <cstdint>
#include <cmath>
#include <vector>
#include <array>
#include <unordered_map>
#include <optional>
#include <algorithm>
#include <string_view>
#include "stv/vision/contracts/spatial_contracts.hpp"
#include "stv/geometry3d/camera_intrinsics.hpp"

namespace stv::memory {

/**
 * @brief Represents a single 3D surface element (surfel) in object-centric coordinates.
 * Conforms to Planlama-19 Section 8.5 & Section 24 Faz 13.
 */
struct SurfelPoint3D {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float nx{0.0f};
    float ny{0.0f};
    float nz{1.0f};
    uint8_t r{200};
    uint8_t g{200};
    uint8_t b{200};
    float weight{1.0f};
    uint16_t observation_count{1};

    [[nodiscard]] stv::vision::Point3D<float> position() const noexcept {
        return {x, y, z};
    }

    [[nodiscard]] stv::vision::Point3D<float> normal() const noexcept {
        return {nx, ny, nz};
    }
};

/**
 * @brief Axis-aligned 3D bounding box in object canonical coordinates.
 */
struct BoundingBox3D {
    float min_x{0.0f};
    float max_x{0.0f};
    float min_y{0.0f};
    float max_y{0.0f};
    float min_z{0.0f};
    float max_z{0.0f};

    [[nodiscard]] float extent_x() const noexcept { return max_x - min_x; }
    [[nodiscard]] float extent_y() const noexcept { return max_y - min_y; }
    [[nodiscard]] float extent_z() const noexcept { return max_z - min_z; }
    [[nodiscard]] float volume() const noexcept { return extent_x() * extent_y() * extent_z(); }
};

/**
 * @brief Tracks 360-degree viewing azimuth & elevation distribution around the object.
 * Divides the view sphere into 16 discrete angular bins (8 azimuth sectors x 2 elevation tiers).
 */
struct ViewpointCoverageTracker {
    static constexpr size_t kNumAzimuthBins = 8;
    static constexpr size_t kNumElevationBins = 2;
    static constexpr size_t kTotalBins = kNumAzimuthBins * kNumElevationBins; // 16

    std::array<uint32_t, kTotalBins> bin_counts{};

    void record_viewpoint(float azimuth_rad, float elevation_rad) noexcept {
        // Azimuth normalized to [0, 2pi)
        float az = std::fmod(azimuth_rad, 2.0f * 3.14159265f);
        if (az < 0.0f) az += 2.0f * 3.14159265f;
        int az_idx = std::clamp(static_cast<int>(az / (2.0f * 3.14159265f / kNumAzimuthBins)), 0, static_cast<int>(kNumAzimuthBins - 1));

        // Elevation in [-pi/2, pi/2] -> lower if <= 0, upper if > 0
        int el_idx = (elevation_rad > 0.0f) ? 1 : 0;

        size_t bin_idx = static_cast<size_t>(el_idx * kNumAzimuthBins + az_idx);
        if (bin_idx < kTotalBins) {
            bin_counts[bin_idx]++;
        }
    }

    [[nodiscard]] float coverage_score() const noexcept {
        size_t occupied = 0;
        for (size_t i = 0; i < kTotalBins; ++i) {
            if (bin_counts[i] > 0) occupied++;
        }
        return static_cast<float>(occupied) / static_cast<float>(kTotalBins);
    }

    [[nodiscard]] uint32_t total_observations() const noexcept {
        uint32_t sum = 0;
        for (size_t i = 0; i < kTotalBins; ++i) {
            sum += bin_counts[i];
        }
        return sum;
    }
};

/**
 * @brief Configuration parameters for 3D object geometry memory and voxel fusion.
 */
struct Object3DMemoryConfig {
    float voxel_size_m{0.005f};         // 5mm voxel resolution
    float max_voxel_weight{50.0f};      // Maximum saturation weight for a surfel
    float min_depth_m{0.05f};           // Minimum valid depth
    float max_depth_m{5.0f};            // Maximum valid depth
    float max_pose_uncertainty_m{0.15f};// Reject/downweight if pose translation covariance exceeds 15cm
};

/**
 * @brief C++20 Object-Centric Multi-View 3D Memory Engine.
 * Fuses depth observations into a canonical local frame, tracking coverage and geometry quality.
 */
class Object3DMemory {
public:
    explicit Object3DMemory(Object3DMemoryConfig config = Object3DMemoryConfig{})
        : config_(config) {}

    /**
     * @brief Integrates a masked point cloud into the object's canonical voxel memory.
     * Points must be in object-centric coordinates: p_obj = T_O_C * p_cam.
     *
     * @param object_points Points in object frame.
     * @param colors RGB colors for each point.
     * @param base_weight Confidence weight derived from depth and pose uncertainty.
     * @param viewing_azimuth_rad Viewing azimuth in object frame.
     * @param viewing_elevation_rad Viewing elevation in object frame.
     */
    void fuse_points(
        const std::vector<stv::vision::Point3D<float>>& object_points,
        const std::vector<std::array<uint8_t, 3>>& colors,
        float base_weight,
        float viewing_azimuth_rad,
        float viewing_elevation_rad
    );

    /**
     * @brief Deprojects a masked 2D depth map and transforms into canonical object coordinates.
     * p_cam = K^{-1} * [u, v, 1]^T * depth
     * p_obj = R_C_O^T * (p_cam - t_C_O)
     */
    [[nodiscard]] std::vector<stv::vision::Point3D<float>> deproject_masked_depth_to_object(
        const float* depth_data,
        const uint8_t* mask_data,
        size_t width,
        size_t height,
        const stv::geometry3d::PinholeIntrinsics& intrinsics,
        const std::array<double, 9>& R_C_O,
        const std::array<double, 3>& t_C_O
    ) const;

    [[nodiscard]] size_t surfel_count() const noexcept { return surfels_.size(); }
    [[nodiscard]] bool empty() const noexcept { return surfels_.empty(); }

    [[nodiscard]] std::vector<SurfelPoint3D> get_surfels() const;
    [[nodiscard]] BoundingBox3D bounding_box() const noexcept;
    [[nodiscard]] stv::vision::Point3D<float> centroid() const noexcept;

    [[nodiscard]] const ViewpointCoverageTracker& coverage_tracker() const noexcept {
        return coverage_;
    }

    [[nodiscard]] float geometry_quality_score() const noexcept;

    void clear() noexcept {
        voxel_map_.clear();
        surfels_.clear();
        coverage_ = ViewpointCoverageTracker{};
    }

    [[nodiscard]] const Object3DMemoryConfig& config() const noexcept { return config_; }

private:
    struct VoxelKey {
        int32_t x;
        int32_t y;
        int32_t z;

        bool operator==(const VoxelKey& o) const noexcept {
            return x == o.x && y == o.y && z == o.z;
        }
    };

    struct VoxelKeyHash {
        std::size_t operator()(const VoxelKey& k) const noexcept {
            // Standard prime spatial hashing
            return static_cast<size_t>(k.x * 73856093 ^ k.y * 19349663 ^ k.z * 83492791);
        }
    };

    Object3DMemoryConfig config_;
    ViewpointCoverageTracker coverage_;
    std::unordered_map<VoxelKey, size_t, VoxelKeyHash> voxel_map_;
    std::vector<SurfelPoint3D> surfels_;
};

} // namespace stv::memory
