#include "test_framework.hpp"
#include "stv/vision/tasks.hpp"

#include <vector>

using namespace stv::vision;

STV_TEST(TaskZooTest, CapabilitiesExpansion) {
    TaskCapabilities caps{};
    caps.supported_tasks_mask = static_cast<uint32_t>(
        TaskKind::Semantic | TaskKind::Panoptic | TaskKind::Keypoints | TaskKind::Retrieval
    );

    ASSERT_TRUE(caps.supports_semantic());
    ASSERT_TRUE(caps.supports_panoptic());
    ASSERT_TRUE(caps.supports_keypoints());
    ASSERT_TRUE(caps.supports_retrieval());
    ASSERT_FALSE(caps.supports_detection());
    ASSERT_FALSE(caps.supports_classification());
}

STV_TEST(TaskZooTest, SemanticResultView) {
    std::vector<int32_t> mask(64 * 64, 0);
    mask[10 * 64 + 10] = 3; // Class 3

    TaskOutputView out = TaskOutputView::ForSemantic(mask.data(), 64, 64, 5, 255);
    ASSERT_EQ(static_cast<uint32_t>(out.task_kind), static_cast<uint32_t>(TaskKind::Semantic));
    ASSERT_EQ(out.semantic.width, 64);
    ASSERT_EQ(out.semantic.height, 64);
    ASSERT_EQ(out.semantic.num_classes, 5);
    ASSERT_EQ(out.semantic.ignore_index, 255);
    ASSERT_EQ(out.semantic.mask_labels[10 * 64 + 10], 3);
}

STV_TEST(TaskZooTest, PanopticResultView) {
    std::vector<int32_t> panoptic_map(64 * 64, 0);
    std::vector<int32_t> categories(10, 0);
    std::vector<uint8_t> is_thing(10, 0);

    panoptic_map[0] = 1; // Segment 1
    categories[1] = 0;   // Target class
    is_thing[1] = 1;     // Thing

    TaskOutputView out = TaskOutputView::ForPanoptic(
        panoptic_map.data(), categories.data(), is_thing.data(), 64, 64, 10
    );
    ASSERT_EQ(static_cast<uint32_t>(out.task_kind), static_cast<uint32_t>(TaskKind::Panoptic));
    ASSERT_EQ(out.panoptic.width, 64);
    ASSERT_EQ(out.panoptic.height, 64);
    ASSERT_EQ(out.panoptic.max_segments, 10);
    ASSERT_EQ(out.panoptic.panoptic_map[0], 1);
    ASSERT_EQ(out.panoptic.is_thing[1], 1);
}

STV_TEST(TaskZooTest, KeypointAndEmbeddingResultViews) {
    // Pose / Keypoints
    std::vector<float> kpts(5 * 17 * 3, 0.0f);
    std::vector<float> scores(5, 0.95f);
    TaskOutputView pose_out = TaskOutputView::ForPose(kpts.data(), scores.data(), 5, 17);
    ASSERT_EQ(static_cast<uint32_t>(pose_out.task_kind), static_cast<uint32_t>(TaskKind::Keypoints));
    ASSERT_EQ(pose_out.keypoints.num_keypoints, 17);
    ASSERT_EQ(pose_out.keypoints.max_capacity, 5);

    // Retrieval / Embedding
    std::vector<float> emb(256, 0.1f);
    TaskOutputView emb_out = TaskOutputView::ForEmbedding(emb.data(), 256);
    ASSERT_EQ(static_cast<uint32_t>(emb_out.task_kind), static_cast<uint32_t>(TaskKind::Retrieval));
    ASSERT_EQ(emb_out.embedding.dimension, 256);
    ASSERT_NEAR(emb_out.embedding.embedding[0], 0.1f, 1e-5f);
}
