#pragma once

#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include "stv/vision/contracts/status.hpp"
#include "stv/vision/contracts/coordinate_frame.hpp"
#include "stv/vision/contracts/image_spec.hpp"

namespace stv::vision {

/**
 * TransformRecord tracks precise, invertible geometric scaling and padding
 * applied between original image dimensions and neural network inputs.
 */
struct TransformRecord {
    uint32_t source_width{0};
    uint32_t source_height{0};
    uint32_t target_width{0};
    uint32_t target_height{0};
    float scale_x{1.0f};
    float scale_y{1.0f};
    int32_t pad_left{0};
    int32_t pad_top{0};
    int32_t pad_right{0};
    int32_t pad_bottom{0};
    InterpolationMode interpolation{InterpolationMode::Bilinear};
    BoundaryMode boundary_mode{BoundaryMode::Constant};
    bool antialias{false};
    const char* coordinate_convention{"pixel_center_xy_top_left_v1"};
    uint64_t preprocessing_hash{0};

    [[nodiscard]] Status validate() const noexcept {
        if (source_width == 0 || source_height == 0) {
            return Status::InvalidArgument("TransformRecord source dimensions must be positive");
        }
        if (target_width == 0 || target_height == 0) {
            return Status::InvalidArgument("TransformRecord target dimensions must be positive");
        }
        if (scale_x <= 0.0f || scale_y <= 0.0f) {
            return Status::InvalidArgument("TransformRecord scale factors must be strictly positive");
        }
        return Status::Ok();
    }

    [[nodiscard]] Point2D<float> net_to_source_point(float x, float y) const noexcept {
        return Point2D<float>{
            (x - static_cast<float>(pad_left)) / scale_x,
            (y - static_cast<float>(pad_top)) / scale_y
        };
    }

    [[nodiscard]] Point2D<float> source_to_net_point(float x, float y) const noexcept {
        return Point2D<float>{
            x * scale_x + static_cast<float>(pad_left),
            y * scale_y + static_cast<float>(pad_top)
        };
    }

    [[nodiscard]] BoundingBox<float> net_to_source_bbox(
        const BoundingBox<float>& box,
        bool clip = true
    ) const noexcept {
        auto p1 = net_to_source_point(box.x1, box.y1);
        auto p2 = net_to_source_point(box.x2, box.y2);
        BoundingBox<float> out{
            std::min(p1.x, p2.x),
            std::min(p1.y, p2.y),
            std::max(p1.x, p2.x),
            std::max(p1.y, p2.y)
        };
        if (clip) {
            return out.clip(0.0f, 0.0f, static_cast<float>(source_width), static_cast<float>(source_height));
        }
        return out;
    }

    [[nodiscard]] BoundingBox<float> source_to_net_bbox(
        const BoundingBox<float>& box
    ) const noexcept {
        auto p1 = source_to_net_point(box.x1, box.y1);
        auto p2 = source_to_net_point(box.x2, box.y2);
        return BoundingBox<float>{
            std::min(p1.x, p2.x),
            std::min(p1.y, p2.y),
            std::max(p1.x, p2.x),
            std::max(p1.y, p2.y)
        };
    }

    [[nodiscard]] RotatedBox<float> net_to_source_rotated_box(
        const RotatedBox<float>& rbox
    ) const noexcept {
        auto center = net_to_source_point(rbox.cx, rbox.cy);
        float avg_scale = 0.5f * (scale_x + scale_y);
        float w = (scale_x > 0.0f) ? (rbox.width / scale_x) : rbox.width;
        float h = (scale_y > 0.0f) ? (rbox.height / scale_y) : rbox.height;
        if (std::abs(scale_x - scale_y) < 1e-4f) {
            w = rbox.width / avg_scale;
            h = rbox.height / avg_scale;
        }
        return RotatedBox<float>{center.x, center.y, w, h, rbox.angle_deg};
    }

    [[nodiscard]] RotatedBox<float> source_to_net_rotated_box(
        const RotatedBox<float>& rbox
    ) const noexcept {
        auto center = source_to_net_point(rbox.cx, rbox.cy);
        float w = rbox.width * scale_x;
        float h = rbox.height * scale_y;
        return RotatedBox<float>{center.x, center.y, w, h, rbox.angle_deg};
    }

    [[nodiscard]] std::vector<Point2D<float>> net_to_source_polygon(
        const std::vector<Point2D<float>>& pts
    ) const {
        std::vector<Point2D<float>> out;
        out.reserve(pts.size());
        for (const auto& pt : pts) {
            out.push_back(net_to_source_point(pt.x, pt.y));
        }
        return out;
    }

    [[nodiscard]] std::vector<Point2D<float>> source_to_net_polygon(
        const std::vector<Point2D<float>>& pts
    ) const {
        std::vector<Point2D<float>> out;
        out.reserve(pts.size());
        for (const auto& pt : pts) {
            out.push_back(source_to_net_point(pt.x, pt.y));
        }
        return out;
    }

    /**
     * Creates a standardized TransformRecord for letterbox resizing with integer padding.
     */
    static TransformRecord create_letterbox(
        uint32_t src_w, uint32_t src_h,
        uint32_t target_w, uint32_t target_h
    ) noexcept {
        TransformRecord rec;
        rec.source_width = src_w;
        rec.source_height = src_h;
        rec.target_width = target_w;
        rec.target_height = target_h;

        double rx = static_cast<double>(target_w) / src_w;
        double ry = static_cast<double>(target_h) / src_h;
        double r = std::min(rx, ry);

        uint32_t scaled_w = static_cast<uint32_t>(std::round(r * src_w));
        uint32_t scaled_h = static_cast<uint32_t>(std::round(r * src_h));

        rec.scale_x = static_cast<float>(scaled_w) / static_cast<float>(src_w);
        rec.scale_y = static_cast<float>(scaled_h) / static_cast<float>(src_h);

        int32_t pad_w = static_cast<int32_t>(target_w - scaled_w);
        int32_t pad_h = static_cast<int32_t>(target_h - scaled_h);

        rec.pad_left = pad_w / 2;
        rec.pad_right = pad_w - rec.pad_left;
        rec.pad_top = pad_h / 2;
        rec.pad_bottom = pad_h - rec.pad_top;

        return rec;
    }
};

} // namespace stv::vision
