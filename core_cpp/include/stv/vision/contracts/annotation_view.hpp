#pragma once

#include <vector>
#include <cstdint>
#include "stv/vision/contracts/coordinate_frame.hpp"
#include "stv/vision/contracts/transform_record.hpp"

namespace stv::vision {

/**
 * AnnotationView packages frame-aware geometry collections (bboxes, rotated boxes, polygons)
 * and metadata (class_ids, confidences, pseudo-label status).
 */
struct AnnotationView {
    CoordinateFrameType frame{CoordinateFrameType::OriginalImageFrame};
    std::vector<BoundingBox<float>> boxes;
    std::vector<RotatedBox<float>> rotated_boxes;
    std::vector<std::vector<Point2D<float>>> polygons;
    std::vector<int32_t> class_ids;
    std::vector<float> confidences;
    bool is_pseudo_label{false};
    float pseudo_confidence{1.0f};

    [[nodiscard]] size_t count() const noexcept {
        return boxes.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return boxes.empty() && rotated_boxes.empty() && polygons.empty();
    }

    [[nodiscard]] AnnotationView transform_to(
        CoordinateFrameType target_frame,
        const TransformRecord& record
    ) const {
        if (target_frame == frame) {
            return *this;
        }

        AnnotationView out = *this;
        out.frame = target_frame;

        if (frame == CoordinateFrameType::NetworkInputFrame &&
            target_frame == CoordinateFrameType::OriginalImageFrame) {
            out.boxes.clear();
            out.boxes.reserve(boxes.size());
            for (const auto& b : boxes) {
                out.boxes.push_back(record.net_to_source_bbox(b, true));
            }
            out.rotated_boxes.clear();
            out.rotated_boxes.reserve(rotated_boxes.size());
            for (const auto& rb : rotated_boxes) {
                out.rotated_boxes.push_back(record.net_to_source_rotated_box(rb));
            }
            out.polygons.clear();
            out.polygons.reserve(polygons.size());
            for (const auto& poly : polygons) {
                out.polygons.push_back(record.net_to_source_polygon(poly));
            }
        } else if (frame == CoordinateFrameType::OriginalImageFrame &&
                   target_frame == CoordinateFrameType::NetworkInputFrame) {
            out.boxes.clear();
            out.boxes.reserve(boxes.size());
            for (const auto& b : boxes) {
                out.boxes.push_back(record.source_to_net_bbox(b));
            }
            out.rotated_boxes.clear();
            out.rotated_boxes.reserve(rotated_boxes.size());
            for (const auto& rb : rotated_boxes) {
                out.rotated_boxes.push_back(record.source_to_net_rotated_box(rb));
            }
            out.polygons.clear();
            out.polygons.reserve(polygons.size());
            for (const auto& poly : polygons) {
                out.polygons.push_back(record.source_to_net_polygon(poly));
            }
        }

        return out;
    }
};

} // namespace stv::vision
