#include "test_framework.hpp"
#include "stv/vision/tasks.hpp"
#include "stv/cv/types.hpp"

#include <vector>

using namespace stv::vision;

STV_TEST(TaskContractsTest, TaskStatusBasics) {
    TaskStatus ok_stat = TaskStatus::Ok();
    ASSERT_TRUE(ok_stat.ok());
    ASSERT_EQ(static_cast<int32_t>(ok_stat.code), 0);

    TaskStatus inv_stat = TaskStatus::InvalidArgument("Width must be > 0");
    ASSERT_FALSE(inv_stat.ok());
    ASSERT_EQ(static_cast<int32_t>(inv_stat.code), static_cast<int32_t>(TaskStatusCode::InvalidArgument));

    TaskStatus unsupp_stat = TaskStatus::UnsupportedTask("Task not implemented");
    ASSERT_FALSE(unsupp_stat.ok());
    ASSERT_EQ(static_cast<int32_t>(unsupp_stat.code), static_cast<int32_t>(TaskStatusCode::UnsupportedTask));

    TaskStatus oom_stat = TaskStatus::OutOfMemory("ScratchArena exhausted");
    ASSERT_FALSE(oom_stat.ok());
    ASSERT_EQ(static_cast<int32_t>(oom_stat.code), static_cast<int32_t>(TaskStatusCode::InsufficientMemory));
}

STV_TEST(TaskContractsTest, TaskCapabilitiesBitmask) {
    TaskCapabilities caps{};
    caps.supported_tasks_mask = static_cast<uint32_t>(TaskKind::Detection | TaskKind::Segmentation);

    ASSERT_TRUE(caps.supports_detection());
    ASSERT_TRUE(caps.supports_segmentation());
    ASSERT_FALSE(caps.supports_classification());
    ASSERT_TRUE(caps.supports_task(TaskKind::Detection));
    ASSERT_TRUE(caps.supports_task(TaskKind::Segmentation));
    ASSERT_FALSE(caps.supports_task(TaskKind::Depth));
    ASSERT_EQ(caps.schema_version, 1u);
}

STV_TEST(TaskContractsTest, TaskInputViewValidation) {
    std::vector<uint8_t> img_data(64 * 64 * 3, 128);

    TaskInputView valid_in{};
    valid_in.data = img_data.data();
    valid_in.width = 64;
    valid_in.height = 64;
    valid_in.channels = 3;
    valid_in.stride_bytes = 64 * 3;
    valid_in.sample_id = "sample_test_01";
    valid_in.coordinate_frame_id = 0;

    ASSERT_FALSE(valid_in.empty());
    TaskStatus s1 = valid_in.validate();
    ASSERT_TRUE(s1.ok());

    // Null data
    TaskInputView invalid_null = valid_in;
    invalid_null.data = nullptr;
    ASSERT_TRUE(invalid_null.empty());
    ASSERT_FALSE(invalid_null.validate().ok());

    // Non-positive dimensions
    TaskInputView invalid_dim = valid_in;
    invalid_dim.width = 0;
    ASSERT_FALSE(invalid_dim.validate().ok());

    // Invalid channel count
    TaskInputView invalid_ch = valid_in;
    invalid_ch.channels = 5;
    ASSERT_FALSE(invalid_ch.validate().ok());

    // Stride too small
    TaskInputView invalid_stride = valid_in;
    invalid_stride.stride_bytes = 10;
    ASSERT_FALSE(invalid_stride.validate().ok());
}

STV_TEST(TaskContractsTest, TaskOutputViewAppending) {
    float boxes[40];
    float scores[10];
    int32_t labels[10];

    TaskOutputView out = TaskOutputView::ForDetection(boxes, scores, labels, 10);
    ASSERT_EQ(static_cast<uint32_t>(out.task_kind), static_cast<uint32_t>(TaskKind::Detection));
    ASSERT_EQ(out.detection.count, 0);
    ASSERT_EQ(out.detection.max_capacity, 10);

    // Append detections
    bool app1 = out.detection.append(10.0f, 20.0f, 100.0f, 150.0f, 0.92f, 1);
    ASSERT_TRUE(app1);
    ASSERT_EQ(out.detection.count, 1);
    ASSERT_EQ(out.detection.boxes[0], 10.0f);
    ASSERT_EQ(out.detection.boxes[1], 20.0f);
    ASSERT_EQ(out.detection.scores[0], 0.92f);
    ASSERT_EQ(out.detection.labels[0], 1);

    // Fill to capacity
    for (int i = 1; i < 10; ++i) {
        ASSERT_TRUE(out.detection.append(0.0f, 0.0f, 1.0f, 1.0f, 0.5f, 0));
    }
    ASSERT_EQ(out.detection.count, 10);
    ASSERT_FALSE(out.detection.can_append());
    // Append beyond capacity fails gracefully
    ASSERT_FALSE(out.detection.append(0.0f, 0.0f, 1.0f, 1.0f, 0.5f, 0));
}

STV_TEST(TaskContractsTest, ReferenceModelExecution) {
    ReferenceDetectionModel model;
    TaskCapabilities caps = model.capabilities();
    ASSERT_TRUE(caps.supports_detection());

    std::vector<uint8_t> img_data(128 * 128 * 3, 200);
    TaskInputView in{};
    in.data = img_data.data();
    in.width = 128;
    in.height = 128;
    in.channels = 3;
    in.stride_bytes = 128 * 3;
    in.sample_id = "eval_001";

    float boxes_buf[40];
    float scores_buf[10];
    int32_t labels_buf[10];
    TaskOutputView out = TaskOutputView::ForDetection(boxes_buf, scores_buf, labels_buf, 10);

    // Initialize scratch arena
    std::vector<uint8_t> arena_backing(64 * 1024, 0);
    stv::cv::ScratchArena arena(arena_backing.data(), arena_backing.size());

    // Run inference
    TaskStatus res = model.run(in, out, arena);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(out.detection.count, 1);
    ASSERT_EQ(out.detection.labels[0], 1);
    ASSERT_NEAR(out.detection.scores[0], 0.95f, 1e-4f);
    ASSERT_NEAR(out.detection.boxes[0], 12.8f, 1e-3f); // 128 * 0.1
    ASSERT_NEAR(out.detection.boxes[2], 115.2f, 1e-3f); // 128 * 0.9
    ASSERT_TRUE(out.diagnostics.peak_scratch_bytes > 0u);

    // Reject unsupported task view
    int32_t class_labels[5];
    float class_scores[5];
    TaskOutputView wrong_out = TaskOutputView::ForClassification(class_labels, class_scores, 5);
    TaskStatus wrong_res = model.run(in, wrong_out, arena);
    ASSERT_FALSE(wrong_res.ok());
    ASSERT_EQ(static_cast<int32_t>(wrong_res.code), static_cast<int32_t>(TaskStatusCode::UnsupportedTask));

    // Reject invalid input view
    TaskInputView invalid_in = in;
    invalid_in.width = -1;
    TaskStatus inv_res = model.run(invalid_in, out, arena);
    ASSERT_FALSE(inv_res.ok());
    ASSERT_EQ(static_cast<int32_t>(inv_res.code), static_cast<int32_t>(TaskStatusCode::InvalidArgument));
}
