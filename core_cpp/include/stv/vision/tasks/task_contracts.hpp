#pragma once

#include <cstdint>
#include <cstddef>
#include "stv/cv/types.hpp"
#include "stv/vision/tasks/task_status.hpp"
#include "stv/vision/tasks/task_capabilities.hpp"

namespace stv::vision {

/**
 * Non-allocating borrowed input view for task execution.
 */
struct TaskInputView {
    const uint8_t* data{nullptr};
    int32_t width{0};
    int32_t height{0};
    int32_t stride_bytes{0};
    int32_t channels{3};
    const char* sample_id{"sample_0"};
    uint64_t coordinate_frame_id{0}; // 0 = standard image pixel space

    [[nodiscard]] constexpr bool empty() const noexcept {
        return data == nullptr || width <= 0 || height <= 0 || channels <= 0;
    }

    [[nodiscard]] TaskStatus validate() const noexcept {
        if (data == nullptr) {
            return TaskStatus::InvalidArgument("TaskInputView: data pointer is null");
        }
        if (width <= 0 || height <= 0) {
            return TaskStatus::InvalidArgument("TaskInputView: dimensions must be positive");
        }
        if (channels != 1 && channels != 3 && channels != 4) {
            return TaskStatus::InvalidArgument("TaskInputView: channels must be 1, 3, or 4");
        }
        if (stride_bytes < width * channels) {
            return TaskStatus::InvalidArgument("TaskInputView: stride is smaller than row width");
        }
        return TaskStatus::Ok();
    }
};

/**
 * Non-allocating borrowed output view for object detection.
 */
struct DetectionResultView {
    float* boxes{nullptr};       // Layout: [count * 4] (x1, y1, x2, y2)
    float* scores{nullptr};      // Layout: [count]
    int32_t* labels{nullptr};    // Layout: [count]
    int32_t count{0};
    int32_t max_capacity{0};

    [[nodiscard]] inline bool can_append() const noexcept {
        return count < max_capacity;
    }

    inline bool append(float x1, float y1, float x2, float y2, float score, int32_t label) noexcept {
        if (count >= max_capacity || boxes == nullptr || scores == nullptr || labels == nullptr) {
            return false;
        }
        boxes[count * 4 + 0] = x1;
        boxes[count * 4 + 1] = y1;
        boxes[count * 4 + 2] = x2;
        boxes[count * 4 + 3] = y2;
        scores[count] = score;
        labels[count] = label;
        count++;
        return true;
    }
};

/**
 * Non-allocating borrowed output view for image classification.
 */
struct ClassificationResultView {
    int32_t* topk_labels{nullptr};
    float* topk_scores{nullptr};
    int32_t count{0};
    int32_t max_capacity{0};

    inline bool append(int32_t label, float score) noexcept {
        if (count >= max_capacity || topk_labels == nullptr || topk_scores == nullptr) {
            return false;
        }
        topk_labels[count] = label;
        topk_scores[count] = score;
        count++;
        return true;
    }
};

/**
 * Non-allocating borrowed output view for instance segmentation.
 */
struct SegmentationResultView {
    uint8_t* masks{nullptr}; // Row-major binary masks
    int32_t mask_width{0};
    int32_t mask_height{0};
    int32_t count{0};
    int32_t max_capacity{0};
};

/**
 * Non-allocating borrowed output view for semantic segmentation.
 */
struct SemanticResultView {
    int32_t* mask_labels{nullptr}; // Row-major class index [width * height]
    int32_t width{0};
    int32_t height{0};
    int32_t num_classes{0};
    int32_t ignore_index{255};
};

/**
 * Non-allocating borrowed output view for panoptic segmentation.
 */
struct PanopticResultView {
    int32_t* panoptic_map{nullptr};       // Row-major segment IDs [width * height]
    int32_t* segment_categories{nullptr}; // Category ID per segment [max_segments]
    uint8_t* is_thing{nullptr};            // 1 if thing, 0 if stuff [max_segments]
    int32_t num_segments{0};
    int32_t max_segments{0};
    int32_t width{0};
    int32_t height{0};
};

/**
 * Non-allocating borrowed output view for keypoint / human pose estimation.
 */
struct KeypointResultView {
    float* keypoints{nullptr};   // Flat buffer [count * num_keypoints * 3] (x, y, score)
    float* scores{nullptr};      // Instance detection confidence [count]
    int32_t count{0};
    int32_t num_keypoints{17};
    int32_t max_capacity{0};
};

/**
 * Non-allocating borrowed output view for visual embeddings & retrieval.
 */
struct EmbeddingResultView {
    float* embedding{nullptr};   // L2-normalized dense feature vector [dimension]
    int32_t dimension{0};
    int32_t max_dimension{0};
};

/**
 * Non-allocating borrowed output view for dense depth estimation.
 */
struct DepthResultView {
    float* depth_map{nullptr};   // Flat buffer [width * height]
    int32_t width{0};
    int32_t height{0};
    uint8_t scale_mode{0};       // 0 = Relative, 1 = Metric, 2 = Inverse
    float min_depth{0.0f};
    float max_depth{100.0f};
};

/**
 * Non-allocating borrowed output view for industrial patch anomaly detection.
 */
struct AnomalyResultView {
    float anomaly_score{0.0f};   // Image-level aggregate anomaly score
    bool is_anomaly{false};
    float threshold{0.5f};
    float* anomaly_map{nullptr}; // Dense patch/pixel anomaly heatmap [width * height]
    int32_t map_width{0};
    int32_t map_height{0};
    float epistemic_uncertainty{0.0f};
};

/**
 * Non-allocating borrowed output view for OCR and document vision.
 */
struct OCRResultView {
    float* text_boxes{nullptr};  // Flat buffer [count * 4] (x1, y1, x2, y2)
    float* confidences{nullptr}; // [count]
    int32_t* reading_order{nullptr}; // [count]
    int32_t count{0};
    int32_t max_capacity{0};
};

/**
 * Non-allocating borrowed output view for video tracking.
 */
struct VideoTrackResultView {
    int32_t* track_ids{nullptr}; // [count]
    float* boxes{nullptr};       // [count * 4]
    float* scores{nullptr};      // [count]
    int32_t count{0};
    int32_t max_capacity{0};
    float temporal_consistency{1.0f};
    uint64_t frame_index{0};
};

/**
 * Diagnostic and execution telemetry.
 */
struct TaskDiagnostics {
    uint64_t latency_ns{0};
    uint64_t peak_scratch_bytes{0};
    const char* device_name{"cpu"};
    bool used_fallback{false};
};

/**
 * Universal composite task output view.
 */
struct TaskOutputView {
    TaskKind task_kind{TaskKind::Detection};
    uint32_t schema_version{1};
    DetectionResultView detection;
    ClassificationResultView classification;
    SegmentationResultView segmentation;
    SemanticResultView semantic;
    PanopticResultView panoptic;
    KeypointResultView keypoints;
    EmbeddingResultView embedding;
    DepthResultView depth;
    AnomalyResultView anomaly;
    OCRResultView ocr;
    VideoTrackResultView video;
    TaskDiagnostics diagnostics;

    static TaskOutputView ForDetection(float* boxes_buf, float* scores_buf, int32_t* labels_buf, int32_t capacity) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Detection;
        v.schema_version = 1;
        v.detection.boxes = boxes_buf;
        v.detection.scores = scores_buf;
        v.detection.labels = labels_buf;
        v.detection.count = 0;
        v.detection.max_capacity = capacity;
        return v;
    }

    static TaskOutputView ForClassification(int32_t* labels_buf, float* scores_buf, int32_t capacity) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Classification;
        v.schema_version = 1;
        v.classification.topk_labels = labels_buf;
        v.classification.topk_scores = scores_buf;
        v.classification.count = 0;
        v.classification.max_capacity = capacity;
        return v;
    }

    static TaskOutputView ForSemantic(int32_t* mask_labels_buf, int32_t width, int32_t height, int32_t num_classes, int32_t ignore_index = 255) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Semantic;
        v.schema_version = 1;
        v.semantic.mask_labels = mask_labels_buf;
        v.semantic.width = width;
        v.semantic.height = height;
        v.semantic.num_classes = num_classes;
        v.semantic.ignore_index = ignore_index;
        return v;
    }

    static TaskOutputView ForPanoptic(int32_t* panoptic_map, int32_t* segment_categories, uint8_t* is_thing, int32_t width, int32_t height, int32_t max_segments) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Panoptic;
        v.schema_version = 1;
        v.panoptic.panoptic_map = panoptic_map;
        v.panoptic.segment_categories = segment_categories;
        v.panoptic.is_thing = is_thing;
        v.panoptic.width = width;
        v.panoptic.height = height;
        v.panoptic.num_segments = 0;
        v.panoptic.max_segments = max_segments;
        return v;
    }

    static TaskOutputView ForPose(float* kpts_buf, float* scores_buf, int32_t capacity, int32_t num_keypoints = 17) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Keypoints;
        v.schema_version = 1;
        v.keypoints.keypoints = kpts_buf;
        v.keypoints.scores = scores_buf;
        v.keypoints.count = 0;
        v.keypoints.num_keypoints = num_keypoints;
        v.keypoints.max_capacity = capacity;
        return v;
    }

    static TaskOutputView ForEmbedding(float* embedding_buf, int32_t dimension) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Retrieval;
        v.schema_version = 1;
        v.embedding.embedding = embedding_buf;
        v.embedding.dimension = dimension;
        v.embedding.max_dimension = dimension;
        return v;
    }

    static TaskOutputView ForDepth(float* depth_buf, int32_t width, int32_t height, uint8_t scale_mode = 0) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Depth;
        v.schema_version = 1;
        v.depth.depth_map = depth_buf;
        v.depth.width = width;
        v.depth.height = height;
        v.depth.scale_mode = scale_mode;
        v.depth.min_depth = 0.0f;
        v.depth.max_depth = 100.0f;
        return v;
    }

    static TaskOutputView ForAnomaly(float* map_buf, int32_t map_w, int32_t map_h, float threshold = 0.5f) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::Anomaly;
        v.schema_version = 1;
        v.anomaly.anomaly_map = map_buf;
        v.anomaly.map_width = map_w;
        v.anomaly.map_height = map_h;
        v.anomaly.threshold = threshold;
        v.anomaly.is_anomaly = false;
        v.anomaly.anomaly_score = 0.0f;
        return v;
    }

    static TaskOutputView ForOCR(float* boxes_buf, float* conf_buf, int32_t* order_buf, int32_t capacity) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::OCR;
        v.schema_version = 1;
        v.ocr.text_boxes = boxes_buf;
        v.ocr.confidences = conf_buf;
        v.ocr.reading_order = order_buf;
        v.ocr.count = 0;
        v.ocr.max_capacity = capacity;
        return v;
    }

    static TaskOutputView ForVideo(int32_t* track_ids_buf, float* boxes_buf, float* scores_buf, int32_t capacity) noexcept {
        TaskOutputView v{};
        v.task_kind = TaskKind::VideoTracking;
        v.schema_version = 1;
        v.video.track_ids = track_ids_buf;
        v.video.boxes = boxes_buf;
        v.video.scores = scores_buf;
        v.video.count = 0;
        v.video.max_capacity = capacity;
        v.video.temporal_consistency = 1.0f;
        v.video.frame_index = 0;
        return v;
    }
};

} // namespace stv::vision
