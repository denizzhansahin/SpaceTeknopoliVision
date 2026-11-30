#pragma once

#include <cstdint>
#include <cmath>
#include <algorithm>
#include "stv/vision/contracts/status.hpp"
#include "stv/vision/contracts/transform_record.hpp"
#include "stv/vision/contracts/spatial_contracts.hpp"

namespace stv::vision {

/**
 * @brief Explicit single-image perception outcome status (Planlama-19 Phase 4).
 * Ensures empty frames or unknown-only proposals are never silently conflated with known detections.
 */
enum class PerceptionOutcomeStatus : uint8_t {
    OkWithDetections = 0,
    NoDetections = 1,
    UnknownClassProposalsOnly = 2,
    LowImageQuality = 3,
    InvalidPreprocessTrace = 4,
    ModelProvenanceMissing = 5
};

/**
 * @brief Bitmask capability flags for perception model adapters (Planlama-19 Phase 4).
 */
enum class PerceptionCapabilityFlags : uint32_t {
    None                = 0,
    Detection2D         = 1u << 0,
    InstanceMask        = 1u << 1,
    AppearanceEmbedding = 1u << 2,
    MonocularDepth      = 1u << 3,
    MetricDepth         = 1u << 4,
    SurfaceNormals      = 1u << 5,
    OpenVocabProposal   = 1u << 6
};

[[nodiscard]] constexpr inline bool has_perception_capability(
    uint32_t mask,
    PerceptionCapabilityFlags flag
) noexcept {
    return (mask & static_cast<uint32_t>(flag)) != 0u;
}

/**
 * @brief Source image crop reference with border-touch and quality diagnostics (Planlama-19 Phase 4).
 */
struct SourceCropRef {
    ObservationId observation_id{0};
    FrameKey frame_key{};
    BoundingBox<float> bbox_source{};
    uint32_t crop_width{0};
    uint32_t crop_height{0};
    bool touches_image_border{false};
    float sharpness_score{1.0f};
    uint64_t crop_hash_fnv1a{0};

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return observation_id.is_valid() && crop_width > 0 && crop_height > 0 &&
               bbox_source.x2 > bbox_source.x1 && bbox_source.y2 > bbox_source.y1;
    }
};

/**
 * @brief POD single-image 2D/3D region observation contract (Planlama-19 Section 24 - Faz 4).
 */
struct RegionObservation2DView {
    ObservationId observation_id{0};
    FrameKey frame_key{};
    ModelManifestId model_manifest_id{};
    BoundingBox<float> bbox_net{};
    BoundingBox<float> bbox_source{};
    SourceCropRef crop_ref{};
    int32_t class_id{-1};        // -1 indicates class-agnostic / unknown object proposal
    bool is_known_class{false};
    float confidence{0.0f};
    uint32_t mask_area_px{0};
    float embedding_l2_norm{0.0f};
    float quality_score{1.0f};
    ScaleStatus scale_status{ScaleStatus::Unknown};
    bool has_metric_3d_centroid{false};
    Point3D<double> centroid_camera_m{0.0, 0.0, 0.0};
    Covariance3D centroid_covariance_m2{};

    [[nodiscard]] Status validate() const noexcept {
        if (!observation_id.is_valid()) {
            return Status::InvalidArgument("RegionObservation2DView: observation_id must be valid");
        }
        if (!model_manifest_id.is_valid()) {
            return Status::InvalidArgument("RegionObservation2DView: model_manifest_id must be valid");
        }
        if (!std::isfinite(confidence) || confidence < 0.0f || confidence > 1.0f) {
            return Status::InvalidArgument("RegionObservation2DView: confidence must be in [0, 1]");
        }
        if (!is_known_class && class_id >= 0) {
            return Status::InvalidArgument("RegionObservation2DView: unknown class proposal must have class_id < 0");
        }
        if (has_metric_3d_centroid) {
            if (scale_status == ScaleStatus::RelativeUnscaled || scale_status == ScaleStatus::Unknown) {
                return Status::ScaleAmbiguous(
                    "RegionObservation2DView: metric 3D centroid cannot be claimed under RelativeUnscaled/Unknown scale"
                );
            }
            if (centroid_camera_m.z <= 0.0 || !std::isfinite(centroid_camera_m.z)) {
                return Status::DepthInvalid("RegionObservation2DView: 3D centroid depth Z must be > 0");
            }
            auto cov_st = centroid_covariance_m2.validate_psd();
            if (!cov_st.ok()) {
                return cov_st;
            }
        }
        return Status::Ok();
    }
};

/**
 * @brief Maps a network-space bounding box back to original source image coordinates using TransformRecord,
 * and populates SourceCropRef with border-touch detection (Planlama-19 Phase 4).
 */
[[nodiscard]] inline Status map_box_net_to_source(
    const BoundingBox<float>& bbox_net,
    const TransformRecord& record,
    ObservationId obs_id,
    const FrameKey& frame_key,
    BoundingBox<float>& out_bbox_source,
    SourceCropRef& out_crop_ref,
    float border_margin_px = 1.5f
) noexcept {
    auto st = record.validate();
    if (!st.ok()) {
        return st;
    }
    if (!std::isfinite(bbox_net.x1) || !std::isfinite(bbox_net.y1) ||
        !std::isfinite(bbox_net.x2) || !std::isfinite(bbox_net.y2)) {
        return Status::NumericFailure("map_box_net_to_source: bbox_net contains NaN or Inf");
    }

    out_bbox_source = record.net_to_source_bbox(bbox_net, true);
    const float w = out_bbox_source.x2 - out_bbox_source.x1;
    const float h = out_bbox_source.y2 - out_bbox_source.y1;
    if (w <= 0.0f || h <= 0.0f) {
        return Status::InvalidArgument("map_box_net_to_source: mapped source box has non-positive area");
    }

    out_crop_ref.observation_id = obs_id;
    out_crop_ref.frame_key = frame_key;
    out_crop_ref.bbox_source = out_bbox_source;
    out_crop_ref.crop_width = std::max(1u, static_cast<uint32_t>(std::round(w)));
    out_crop_ref.crop_height = std::max(1u, static_cast<uint32_t>(std::round(h)));
    out_crop_ref.touches_image_border =
        (out_bbox_source.x1 <= border_margin_px) ||
        (out_bbox_source.y1 <= border_margin_px) ||
        (out_bbox_source.x2 >= static_cast<float>(record.source_width) - border_margin_px) ||
        (out_bbox_source.y2 >= static_cast<float>(record.source_height) - border_margin_px);

    return Status::Ok();
}

} // namespace stv::vision
