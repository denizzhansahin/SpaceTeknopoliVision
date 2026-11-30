// core_cpp/include/stv/runtime/coordinate_restore.hpp
#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <array>

namespace stv::runtime {

struct RestoreTransform {
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
    uint32_t orig_width = 0;
    uint32_t orig_height = 0;
};

/**
 * @brief Restores a 2D bounding box [xmin, ymin, xmax, ymax] from model input space to original image space.
 */
inline std::array<float, 4> restore_box_to_original(
    const std::array<float, 4>& box,
    const RestoreTransform& transform
) noexcept {
    const float sx = std::max(transform.scale_x, 1e-7f);
    const float sy = std::max(transform.scale_y, 1e-7f);
    const float max_w = static_cast<float>(transform.orig_width);
    const float max_h = static_cast<float>(transform.orig_height);

    float x1 = (box[0] - transform.pad_x) / sx;
    float y1 = (box[1] - transform.pad_y) / sy;
    float x2 = (box[2] - transform.pad_x) / sx;
    float y2 = (box[3] - transform.pad_y) / sy;

    x1 = std::clamp(x1, 0.0f, max_w);
    y1 = std::clamp(y1, 0.0f, max_h);
    x2 = std::clamp(x2, 0.0f, max_w);
    y2 = std::clamp(y2, 0.0f, max_h);

    return {std::min(x1, x2), std::min(y1, y2), std::max(x1, x2), std::max(y1, y2)};
}

/**
 * @brief Restores a 2D polygon (series of [x, y] coordinates) to original image space.
 */
inline std::vector<std::pair<float, float>> restore_polygon_to_original(
    const std::vector<std::pair<float, float>>& polygon,
    const RestoreTransform& transform
) {
    const float sx = std::max(transform.scale_x, 1e-7f);
    const float sy = std::max(transform.scale_y, 1e-7f);
    const float max_w = static_cast<float>(transform.orig_width);
    const float max_h = static_cast<float>(transform.orig_height);

    std::vector<std::pair<float, float>> restored;
    restored.reserve(polygon.size());

    for (const auto& pt : polygon) {
        float x = (pt.first - transform.pad_x) / sx;
        float y = (pt.second - transform.pad_y) / sy;
        x = std::clamp(x, 0.0f, max_w);
        y = std::clamp(y, 0.0f, max_h);
        restored.emplace_back(x, y);
    }

    return restored;
}

/**
 * @brief Restores an Oriented Bounding Box (OBB) [cx, cy, w, h, angle_rad] from model input space to original image space.
 */
inline std::array<float, 5> restore_rotated_box_to_original(
    float cx, float cy, float w, float h, float angle_rad,
    const RestoreTransform& transform
) noexcept {
    const float sx = std::max(transform.scale_x, 1e-7f);
    const float sy = std::max(transform.scale_y, 1e-7f);
    const float max_w = static_cast<float>(transform.orig_width);
    const float max_h = static_cast<float>(transform.orig_height);

    float restored_cx = (cx - transform.pad_x) / sx;
    float restored_cy = (cy - transform.pad_y) / sy;
    float restored_w = w / sx;
    float restored_h = h / sy;

    restored_cx = std::clamp(restored_cx, 0.0f, max_w);
    restored_cy = std::clamp(restored_cy, 0.0f, max_h);

    return {restored_cx, restored_cy, restored_w, restored_h, angle_rad};
}

} // namespace stv::runtime
