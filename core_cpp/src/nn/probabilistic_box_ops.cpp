// core_cpp/src/nn/probabilistic_box_ops.cpp
#include "stv/nn/probabilistic_box_ops.hpp"

namespace stv::nn::probabilistic {

void ProbabilisticGeometryKernel::batch_nwd_similarity(
    const float* __restrict pred_boxes,
    const float* __restrict gt_boxes,
    float* __restrict out_nwd,
    size_t num_boxes,
    float tau_scale
) noexcept {
    if (pred_boxes == nullptr || gt_boxes == nullptr || out_nwd == nullptr || num_boxes == 0) {
        return;
    }

    const float inv_tau = 1.0f / (tau_scale > 1e-6f ? tau_scale : 0.05f);

    for (size_t i = 0; i < num_boxes; ++i) {
        const size_t idx = i * 4;
        const float dx = pred_boxes[idx + 0] - gt_boxes[idx + 0];
        const float dy = pred_boxes[idx + 1] - gt_boxes[idx + 1];
        const float dw = pred_boxes[idx + 2] - gt_boxes[idx + 2];
        const float dh = pred_boxes[idx + 3] - gt_boxes[idx + 3];

        const float w2_sq = (dx * dx + dy * dy) + 0.25f * (dw * dw + dh * dh);
        const float w2_dist = std::sqrt(std::max(0.0f, w2_sq));
        out_nwd[i] = std::exp(-w2_dist * inv_tau);
    }
}

void ProbabilisticGeometryKernel::batch_evaluate_dirichlet(
    const float* __restrict logits,
    int32_t num_queries,
    int32_t num_classes,
    DirichletPrediction* __restrict out_preds,
    float max_uncertainty_thresh
) noexcept {
    if (logits == nullptr || out_preds == nullptr || num_queries <= 0 || num_classes <= 0) {
        return;
    }

    const float K = static_cast<float>(num_classes);

    for (int32_t q = 0; q < num_queries; ++q) {
        const float* query_logits = logits + q * num_classes;
        float sum_alpha = 0.0f;
        float max_alpha = -1.0f;
        int32_t best_cls = 0;

        for (int32_t c = 0; c < num_classes; ++c) {
            const float z = std::clamp(query_logits[c], -20.0f, 20.0f);
            const float evidence = (z > 15.0f) ? z : std::log1pf(std::exp(z));
            const float alpha = evidence + 1.0f;
            sum_alpha += alpha;
            if (alpha > max_alpha) {
                max_alpha = alpha;
                best_cls = c;
            }
        }

        const float inv_strength = 1.0f / (sum_alpha + 1e-7f);
        const float uncertainty = K * inv_strength;
        const float expected_p = max_alpha * inv_strength;
        const float belief = (max_alpha - 1.0f) * inv_strength;

        out_preds[q] = DirichletPrediction{
            best_cls,
            expected_p,
            belief,
            uncertainty,
            (uncertainty > max_uncertainty_thresh)
        };
    }
}

void ProbabilisticGeometryKernel::batch_log_euclidean_distance(
    const Sym2Matrix* __restrict cov1,
    const Sym2Matrix* __restrict cov2,
    float* __restrict out_dist,
    size_t count
) noexcept {
    if (cov1 == nullptr || cov2 == nullptr || out_dist == nullptr || count == 0) {
        return;
    }

    for (size_t i = 0; i < count; ++i) {
        out_dist[i] = compute_log_euclidean_distance(cov1[i], cov2[i]);
    }
}

} // namespace stv::nn::probabilistic
