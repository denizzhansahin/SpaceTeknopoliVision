// core_cpp/src/memory/object_3d_memory.cpp
#include "stv/memory/object_3d_memory.hpp"
#include <cmath>
#include <limits>

namespace stv::memory {

std::vector<stv::vision::Point3D<float>> Object3DMemory::deproject_masked_depth_to_object(
    const float* depth_data,
    const uint8_t* mask_data,
    size_t width,
    size_t height,
    const stv::geometry3d::PinholeIntrinsics& intrinsics,
    const std::array<double, 9>& R_C_O,
    const std::array<double, 3>& t_C_O
) const {
    std::vector<stv::vision::Point3D<float>> out_points;
    if (!depth_data || !mask_data || width == 0 || height == 0) {
        return out_points;
    }

    const double fx = intrinsics.fx;
    const double fy = intrinsics.fy;
    const double cx = intrinsics.cx;
    const double cy = intrinsics.cy;

    if (fx <= 0.0 || fy <= 0.0) {
        return out_points;
    }

    out_points.reserve(width * height / 16);

    for (size_t v = 0; v < height; ++v) {
        for (size_t u = 0; u < width; ++u) {
            size_t idx = v * width + u;
            if (mask_data[idx] == 0) {
                continue;
            }

            float d = depth_data[idx];
            if (!std::isfinite(d) || d < config_.min_depth_m || d > config_.max_depth_m) {
                continue;
            }

            // 1. Camera-frame deprojection: p_cam = K^{-1} * [u, v, 1]^T * d
            double xc = (static_cast<double>(u) - cx) * static_cast<double>(d) / fx;
            double yc = (static_cast<double>(v) - cy) * static_cast<double>(d) / fy;
            double zc = static_cast<double>(d);

            // 2. Relative translation: p_rel = p_cam - t_C_O
            double rx = xc - t_C_O[0];
            double ry = yc - t_C_O[1];
            double rz = zc - t_C_O[2];

            // 3. Object-centric rotation: p_obj = R_{C_O}^T * p_rel
            // R_C_O is row-major:
            // R_C_O^T has rows equal to columns of R_C_O:
            // row 0: R[0], R[3], R[6]
            // row 1: R[1], R[4], R[7]
            // row 2: R[2], R[5], R[8]
            double xo = R_C_O[0] * rx + R_C_O[3] * ry + R_C_O[6] * rz;
            double yo = R_C_O[1] * rx + R_C_O[4] * ry + R_C_O[7] * rz;
            double zo = R_C_O[2] * rx + R_C_O[5] * ry + R_C_O[8] * rz;

            out_points.push_back({
                static_cast<float>(xo),
                static_cast<float>(yo),
                static_cast<float>(zo)
            });
        }
    }

    return out_points;
}

void Object3DMemory::fuse_points(
    const std::vector<stv::vision::Point3D<float>>& object_points,
    const std::vector<std::array<uint8_t, 3>>& colors,
    float base_weight,
    float viewing_azimuth_rad,
    float viewing_elevation_rad
) {
    if (object_points.empty() || base_weight <= 1e-4f) {
        return;
    }

    coverage_.record_viewpoint(viewing_azimuth_rad, viewing_elevation_rad);

    const float voxel_size = config_.voxel_size_m;
    const float inv_voxel = 1.0f / (voxel_size > 1e-5f ? voxel_size : 0.005f);
    const bool has_colors = (colors.size() == object_points.size());

    for (size_t i = 0; i < object_points.size(); ++i) {
        const auto& pt = object_points[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
            continue;
        }

        VoxelKey key{
            static_cast<int32_t>(std::floor(pt.x * inv_voxel)),
            static_cast<int32_t>(std::floor(pt.y * inv_voxel)),
            static_cast<int32_t>(std::floor(pt.z * inv_voxel))
        };

        auto it = voxel_map_.find(key);
        if (it != voxel_map_.end()) {
            size_t idx = it->second;
            auto& surfel = surfels_[idx];

            float old_w = surfel.weight;
            float new_w = std::min(old_w + base_weight, config_.max_voxel_weight);
            float sum_w = old_w + base_weight;

            surfel.x = (old_w * surfel.x + base_weight * pt.x) / sum_w;
            surfel.y = (old_w * surfel.y + base_weight * pt.y) / sum_w;
            surfel.z = (old_w * surfel.z + base_weight * pt.z) / sum_w;
            surfel.weight = new_w;
            surfel.observation_count++;

            if (has_colors) {
                const auto& col = colors[i];
                surfel.r = static_cast<uint8_t>(std::clamp((old_w * surfel.r + base_weight * col[0]) / sum_w, 0.0f, 255.0f));
                surfel.g = static_cast<uint8_t>(std::clamp((old_w * surfel.g + base_weight * col[1]) / sum_w, 0.0f, 255.0f));
                surfel.b = static_cast<uint8_t>(std::clamp((old_w * surfel.b + base_weight * col[2]) / sum_w, 0.0f, 255.0f));
            }
        } else {
            SurfelPoint3D new_surfel;
            new_surfel.x = pt.x;
            new_surfel.y = pt.y;
            new_surfel.z = pt.z;
            new_surfel.weight = base_weight;
            new_surfel.observation_count = 1;

            if (has_colors) {
                new_surfel.r = colors[i][0];
                new_surfel.g = colors[i][1];
                new_surfel.b = colors[i][2];
            }

            size_t new_idx = surfels_.size();
            surfels_.push_back(new_surfel);
            voxel_map_[key] = new_idx;
        }
    }
}

std::vector<SurfelPoint3D> Object3DMemory::get_surfels() const {
    return surfels_;
}

BoundingBox3D Object3DMemory::bounding_box() const noexcept {
    if (surfels_.empty()) {
        return BoundingBox3D{};
    }

    float min_x = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    float min_z = std::numeric_limits<float>::infinity();
    float max_z = -std::numeric_limits<float>::infinity();

    for (const auto& s : surfels_) {
        min_x = std::min(min_x, s.x);
        max_x = std::max(max_x, s.x);
        min_y = std::min(min_y, s.y);
        max_y = std::max(max_y, s.y);
        min_z = std::min(min_z, s.z);
        max_z = std::max(max_z, s.z);
    }

    return BoundingBox3D{min_x, max_x, min_y, max_y, min_z, max_z};
}

stv::vision::Point3D<float> Object3DMemory::centroid() const noexcept {
    if (surfels_.empty()) {
        return {0.0f, 0.0f, 0.0f};
    }

    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_z = 0.0;
    double sum_w = 0.0;

    for (const auto& s : surfels_) {
        double w = static_cast<double>(s.weight);
        sum_x += static_cast<double>(s.x) * w;
        sum_y += static_cast<double>(s.y) * w;
        sum_z += static_cast<double>(s.z) * w;
        sum_w += w;
    }

    if (sum_w < 1e-6) {
        return {0.0f, 0.0f, 0.0f};
    }

    return {
        static_cast<float>(sum_x / sum_w),
        static_cast<float>(sum_y / sum_w),
        static_cast<float>(sum_z / sum_w)
    };
}

float Object3DMemory::geometry_quality_score() const noexcept {
    if (surfels_.empty()) {
        return 0.0f;
    }

    float s_cov = coverage_.coverage_score();
    float s_density = std::min(1.0f, static_cast<float>(surfels_.size()) / 250.0f);
    float s_obs = std::min(1.0f, static_cast<float>(coverage_.total_observations()) / 4.0f);

    float composite = 0.40f * s_cov + 0.40f * s_density + 0.20f * s_obs;
    return std::clamp(composite, 0.0f, 1.0f);
}

} // namespace stv::memory
