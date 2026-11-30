#include "test_framework.hpp"
#include "stv/vision/tasks/task_capabilities.hpp"
#include "stv/vision/tasks/task_contracts.hpp"
#include "stv/vision/anomaly/memory_bank_matcher.hpp"
#include "stv/vision/ocr/ctc_beam_search.hpp"
#include "stv/vision/domain/domain_distance.hpp"
#include "stv/stream/temporal_consistency.hpp"
#include "stv/telemetry/node_telemetry.hpp"

#include <vector>
#include <cmath>
#include <cstring>

using namespace stv::vision;
using namespace stv::vision::anomaly;
using namespace stv::vision::ocr;
using namespace stv::vision::domain;
using namespace stv::stream;
using namespace stv::telemetry;

STV_TEST(VideoAnomalyOCRTest, TaskCapabilitiesExpansion) {
    TaskCapabilities caps{};
    caps.supported_tasks_mask = static_cast<uint32_t>(TaskKind::Depth | TaskKind::Anomaly | TaskKind::OCR | TaskKind::VideoTracking);

    ASSERT_TRUE(caps.supports_depth());
    ASSERT_TRUE(caps.supports_anomaly());
    ASSERT_TRUE(caps.supports_ocr());
    ASSERT_TRUE(caps.supports_video());
    ASSERT_TRUE(!caps.supports_detection());
}

STV_TEST(VideoAnomalyOCRTest, TaskContractsDepthResultView) {
    float depth_buf[16] = {0.0f};
    auto out = TaskOutputView::ForDepth(depth_buf, 4, 4, 1); // 1 = Metric

    ASSERT_TRUE(out.task_kind == TaskKind::Depth);
    ASSERT_EQ(out.depth.width, 4);
    ASSERT_EQ(out.depth.height, 4);
    ASSERT_EQ(static_cast<int>(out.depth.scale_mode), 1);

    out.depth.depth_map[0] = 2.5f;
    ASSERT_NEAR(depth_buf[0], 2.5f, 1e-5f);
}

STV_TEST(VideoAnomalyOCRTest, TaskContractsAnomalyAndOCRViews) {
    float map_buf[9] = {0.0f};
    auto out_anomaly = TaskOutputView::ForAnomaly(map_buf, 3, 3, 0.45f);
    ASSERT_TRUE(out_anomaly.task_kind == TaskKind::Anomaly);
    ASSERT_NEAR(out_anomaly.anomaly.threshold, 0.45f, 1e-5f);

    float boxes_buf[16] = {0.0f};
    float conf_buf[4] = {0.0f};
    int32_t order_buf[4] = {0};
    auto out_ocr = TaskOutputView::ForOCR(boxes_buf, conf_buf, order_buf, 4);
    ASSERT_TRUE(out_ocr.task_kind == TaskKind::OCR);
    ASSERT_EQ(out_ocr.ocr.max_capacity, 4);
}

STV_TEST(VideoAnomalyOCRTest, MemoryBankMatcherNormalAndAnomalous) {
    // Dim = 4, Bank of 2 normal vectors
    float memory_bank[8] = {
        1.0f, 0.0f, 0.0f, 0.0f,  // template 1
        0.0f, 1.0f, 0.0f, 0.0f   // template 2
    };

    // 2 query patches: patch 1 identical to template 1, patch 2 anomalous
    float queries[8] = {
        1.0f, 0.0f, 0.0f, 0.0f,  // normal
        0.0f, 0.0f, 3.0f, 4.0f   // anomalous (L2 dist = 5 to origin, ~sqrt(26))
    };

    float patch_scores[2] = {0.0f};
    float img_score = MemoryBankMatcher::match_patches(queries, 2, memory_bank, 2, 4, patch_scores, 1);

    // Patch 0 should have 0 distance
    ASSERT_NEAR(patch_scores[0], 0.0f, 1e-4f);
    // Patch 1 distance to closest:
    // to t1: (1)^2 + 3^2 + 4^2 = 26 -> sqrt(26) ~ 5.099
    ASSERT_TRUE(patch_scores[1] > 4.0f);
    ASSERT_TRUE(img_score > 4.0f);
}

STV_TEST(VideoAnomalyOCRTest, CTCDecoderGreedySequence) {
    // 4 timesteps, vocab of 4: [0=blank, 1='A', 2='B', 3='C']
    // Desired text: "AB"
    // Frame 0: 'A' (1)
    // Frame 1: 'A' (1) [repeated, should collapse]
    // Frame 2: blank (0)
    // Frame 3: 'B' (2)
    float probs[16] = {
        0.1f, 0.9f, 0.0f, 0.0f,  // t0 -> A
        0.2f, 0.8f, 0.0f, 0.0f,  // t1 -> A (collapse)
        0.9f, 0.0f, 0.1f, 0.0f,  // t2 -> blank
        0.1f, 0.0f, 0.85f, 0.05f  // t3 -> B
    };

    const char vocab[] = "_ABC";
    auto seq = CTCDecoder::decode_greedy(probs, 4, 4, 0, vocab);

    ASSERT_EQ(seq.length, 2);
    ASSERT_EQ(seq.tokens[0], 1);
    ASSERT_EQ(seq.tokens[1], 2);
    ASSERT_EQ(seq.text[0], 'A');
    ASSERT_EQ(seq.text[1], 'B');
    ASSERT_EQ(seq.text[2], '\0');
    ASSERT_TRUE(seq.sequence_confidence > 0.8f);
}

STV_TEST(VideoAnomalyOCRTest, DomainDistanceMMDAndCentroid) {
    // Dim = 2, 3 samples each
    float xs[6] = {1.0f, 1.0f,  1.1f, 0.9f,  0.9f, 1.1f};
    // Identical distribution -> MMD ~ 0
    float mmd_ident = DomainDistance::compute_mmd(xs, 3, xs, 3, 2, 0.5f);
    ASSERT_NEAR(mmd_ident, 0.0f, 1e-5f);

    // Shifted distribution
    float xt[6] = {10.0f, 10.0f, 10.1f, 9.9f, 9.9f, 10.1f};
    float mmd_shifted = DomainDistance::compute_mmd(xs, 3, xt, 3, 2, 0.5f);
    ASSERT_TRUE(mmd_shifted > 0.5f);

    float cent_d = DomainDistance::compute_centroid_distance(xs, 3, xt, 3, 2);
    // Centroids: ~ (1, 1) and (10, 10) -> diff = (9, 9) -> sqrt(162) ~ 12.72
    ASSERT_NEAR(cent_d, std::sqrt(162.0f), 0.2f);
}

STV_TEST(VideoAnomalyOCRTest, TemporalConsistencyWarpAndMaskIoU) {
    uint8_t m_prev[4] = {1, 1, 0, 0};
    uint8_t m_curr[4] = {1, 1, 0, 0};
    float iou_exact = TemporalConsistency::compute_mask_temporal_iou(m_prev, m_curr, 4);
    ASSERT_NEAR(iou_exact, 1.0f, 1e-5f);

    uint8_t m_diff[4] = {1, 0, 0, 0};
    float iou_diff = TemporalConsistency::compute_mask_temporal_iou(m_prev, m_diff, 4);
    ASSERT_NEAR(iou_diff, 0.5f, 1e-5f); // 1 intersection / 2 union = 0.5
}

STV_TEST(VideoAnomalyOCRTest, NodeTelemetryZeroHeap) {
    BoundedTelemetryBuffer<4> buf{};
    ASSERT_EQ(buf.size(), 0u);

    NodeTelemetry ev1{};
    ev1.run_id = 1001;
    ev1.node_id = 42;
    ev1.execute_ns = 150000;
    buf.record(ev1);

    ASSERT_EQ(buf.size(), 1u);
    ASSERT_EQ(buf[0].run_id, 1001u);
    ASSERT_EQ(buf[0].node_id, 42u);
    ASSERT_EQ(buf[0].execute_ns, 150000u);
}
