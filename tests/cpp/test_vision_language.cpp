#include "test_framework.hpp"
#include "stv/nn/vision_language/embedding_contract.hpp"
#include "stv/nn/vision_language/similarity_ops.hpp"
#include "stv/nn/vision_language/prompt_schema.hpp"
#include "stv/nn/vision_language/vocabulary_cache.hpp"
#include "stv/nn/vision_language/text_image_score.hpp"
#include "stv/vision/tasks/prompt.hpp"
#include "stv/vision/tasks/promptable_mask.hpp"
#include "stv/vision/tasks/track_memory.hpp"

#include <vector>
#include <cmath>

using namespace stv::nn::vision_language;
using namespace stv::vision::tasks;

STV_TEST(VisionLanguageTest, EmbeddingNormAndCosineSimilarity) {
    float a[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float b[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    float c[4] = {2.0f, 0.0f, 0.0f, 0.0f};

    ASSERT_NEAR(l2_norm(a, 4), 1.0f, 1e-5f);
    ASSERT_NEAR(l2_norm(c, 4), 2.0f, 1e-5f);

    // Orthogonal vectors -> cosine similarity 0
    ASSERT_NEAR(cosine_similarity(a, b, 4), 0.0f, 1e-5f);

    // Parallel vectors -> cosine similarity 1
    ASSERT_NEAR(cosine_similarity(a, c, 4), 1.0f, 1e-5f);

    EmbeddingView view(a, 4, true);
    ASSERT_TRUE(view.is_valid());
    ASSERT_EQ(view.dimension, 4u);
    ASSERT_TRUE(view.normalized);
}

STV_TEST(VisionLanguageTest, SimilarityMatrixAndSoftmax) {
    // 2 images, 2 text prompts, dim = 2
    // Img 0: [1, 0] (aligned with Text 0)
    // Img 1: [0, 1] (aligned with Text 1)
    float imgs[4] = {1.0f, 0.0f,  0.0f, 1.0f};
    float texts[4] = {1.0f, 0.0f,  0.0f, 1.0f};

    float sim_matrix[4] = {0.0f};
    compute_similarity_matrix(imgs, 2, texts, 2, 2, sim_matrix, true);

    ASSERT_NEAR(sim_matrix[0], 1.0f, 1e-4f); // Img 0, Text 0
    ASSERT_NEAR(sim_matrix[1], 0.0f, 1e-4f); // Img 0, Text 1
    ASSERT_NEAR(sim_matrix[2], 0.0f, 1e-4f); // Img 1, Text 0
    ASSERT_NEAR(sim_matrix[3], 1.0f, 1e-4f); // Img 1, Text 1

    float probs[2] = {0.0f};
    softmax_scores(&sim_matrix[0], 2, 1.0f, probs);
    ASSERT_NEAR(probs[0] + probs[1], 1.0f, 1e-5f);
    ASSERT_TRUE(probs[0] > probs[1]);

    size_t top_idx = 99;
    float top_score = 0.0f;
    top_k_indices(probs, 2, 1, &top_idx, &top_score);
    ASSERT_EQ(top_idx, 0u);
}

STV_TEST(VisionLanguageTest, VocabularyCacheDeterministicKeys) {
    std::string key1 = compute_cache_key("a drone in sky", "rev1", "sha_weights_abc", "prep_norm");
    std::string key2 = compute_cache_key("a drone in sky", "rev1", "sha_weights_abc", "prep_norm");
    std::string key_diff = compute_cache_key("a drone in sky", "rev2", "sha_weights_abc", "prep_norm");

    // Deterministic key generation
    ASSERT_EQ(key1, key2);
    ASSERT_NE(key1, key_diff);

    VocabularyCache cache(10);
    std::vector<float> embed = {0.5f, 0.5f, 0.5f, 0.5f};
    cache.insert(key1, embed);

    auto result = cache.lookup(key1);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 4u);
    ASSERT_EQ(cache.hits(), 1u);

    // Cache invalidation on weight/rev change
    cache.invalidate(key1);
    auto miss = cache.lookup(key1);
    ASSERT_FALSE(miss.has_value());
    ASSERT_EQ(cache.misses(), 1u);
}

STV_TEST(VisionLanguageTest, PromptSchemaAndFactory) {
    Prompt pt = Prompt::FromPoint(120.5f, 64.0f, 1, 0);
    ASSERT_TRUE(pt.type == PromptType::Point);
    ASSERT_TRUE(pt.point.is_positive());
    ASSERT_FALSE(pt.point.is_negative());
    ASSERT_NEAR(pt.point.x, 120.5f, 1e-4f);

    Prompt neg_pt = Prompt::FromPoint(10.0f, 20.0f, -1, 0);
    ASSERT_TRUE(neg_pt.point.is_negative());

    Prompt bx = Prompt::FromBox(10.0f, 10.0f, 50.0f, 60.0f, 1, 0);
    ASSERT_TRUE(bx.type == PromptType::Box);
    ASSERT_NEAR(bx.box.width(), 40.0f, 1e-4f);
    ASSERT_NEAR(bx.box.height(), 50.0f, 1e-4f);
}

STV_TEST(VisionLanguageTest, PromptableMaskCompositeScoreRanking) {
    // 3 candidate masks with varying qualities
    PromptableMaskCandidate c0{
        .mask_data = nullptr,
        .height = 32, .width = 32,
        .model_score = 0.9f,
        .boundary_score = 0.8f,
        .temporal_penalty = 0.1f,
        .conflict_penalty = 0.0f
    };
    PromptableMaskCandidate c1{
        .mask_data = nullptr,
        .height = 32, .width = 32,
        .model_score = 0.5f,
        .boundary_score = 0.4f,
        .temporal_penalty = 0.0f,
        .conflict_penalty = 0.0f
    };
    PromptableMaskCandidate c2{
        .mask_data = nullptr,
        .height = 32, .width = 32,
        .model_score = 0.95f,
        .boundary_score = 0.85f,
        .temporal_penalty = 0.0f,
        .conflict_penalty = 1.0f // High conflict penalty (violates user click)
    };

    std::vector<PromptableMaskCandidate> candidates = {c0, c1, c2};
    size_t best_idx = select_best_mask_candidate(candidates);

    // c0 should win because c2 has heavy conflict penalty despite high model score
    ASSERT_EQ(best_idx, 0u);
}

STV_TEST(VisionLanguageTest, StreamTrackMemoryIsolation) {
    StreamTrackMemory mem(4);

    MaskMemoryRecord rec_cam1{
        .frame_idx = 0,
        .feature_token = {0.1f, 0.2f},
        .area = 100.0f,
        .is_keyframe = true,
        .is_occluded = false
    };

    MaskMemoryRecord rec_cam2{
        .frame_idx = 0,
        .feature_token = {0.9f, 0.8f},
        .area = 250.0f,
        .is_keyframe = true,
        .is_occluded = false
    };

    mem.append_record("stream_cam1", 1, rec_cam1);
    mem.append_record("stream_cam2", 1, rec_cam2);

    // Verify isolation
    ASSERT_TRUE(mem.verify_stream_isolation("stream_cam1", "stream_cam2"));

    auto hist1 = mem.get_history("stream_cam1", 1);
    auto hist2 = mem.get_history("stream_cam2", 1);

    ASSERT_EQ(hist1.size(), 1u);
    ASSERT_EQ(hist2.size(), 1u);
    ASSERT_NEAR(hist1[0].area, 100.0f, 1e-4f);
    ASSERT_NEAR(hist2[0].area, 250.0f, 1e-4f);

    // Reset cam1: should clear cam1 records but retain cam2 untouched
    mem.reset_stream("stream_cam1");
    ASSERT_EQ(mem.get_history("stream_cam1", 1).size(), 0u);
    ASSERT_EQ(mem.get_history("stream_cam2", 1).size(), 1u);
}
