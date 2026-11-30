#include "stv/nn/evidential_uncertainty.hpp"

namespace stv::nn {

EvidentialUncertaintyEngine::EvidentialUncertaintyEngine(float ood_threshold)
    : ood_threshold_(ood_threshold) {}

EvidentialResult EvidentialUncertaintyEngine::compute_uncertainty(
    const float* logits,
    size_t num_classes
) const noexcept {
    EvidentialResult res;
    if (!logits || num_classes == 0) {
        res.epistemic_uncertainty = 1.0f;
        res.evidence_sum = 0.0f;
        res.predicted_class = -1;
        res.is_out_of_distribution = true;
        return res;
    }

    res.probabilities.resize(num_classes, 0.0f);
    res.variances.resize(num_classes, 0.0f);

    float S = 0.0f;
    std::vector<float> alphas(num_classes, 1.0f);

    for (size_t k = 0; k < num_classes; ++k) {
        float evidence_k = stable_softplus(logits[k]);
        alphas[k] = evidence_k + 1.0f;
        S += alphas[k];
    }

    res.evidence_sum = S;
    float inv_S = 1.0f / std::max(S, 1e-7f);
    float u = static_cast<float>(num_classes) * inv_S;
    res.epistemic_uncertainty = std::clamp(u, 0.0f, 1.0f);
    res.is_out_of_distribution = (res.epistemic_uncertainty >= ood_threshold_);

    float max_p = -1.0f;
    int32_t best_c = 0;

    float S_denom = S * S * (S + 1.0f);
    float inv_S_denom = 1.0f / std::max(S_denom, 1e-7f);

    for (size_t k = 0; k < num_classes; ++k) {
        float p_k = alphas[k] * inv_S;
        res.probabilities[k] = p_k;
        res.variances[k] = (alphas[k] * (S - alphas[k])) * inv_S_denom;

        if (p_k > max_p) {
            max_p = p_k;
            best_c = static_cast<int32_t>(k);
        }
    }

    res.predicted_class = best_c;
    return res;
}

void EvidentialUncertaintyEngine::compute_batch_uncertainty(
    const float* logits_batch,
    size_t num_objects,
    size_t num_classes,
    float* out_probabilities,
    float* out_uncertainties,
    uint8_t* out_ood_flags
) const noexcept {
    if (!logits_batch || num_objects == 0 || num_classes == 0) return;

    for (size_t i = 0; i < num_objects; ++i) {
        const float* cur_logits = logits_batch + (i * num_classes);
        EvidentialResult res = compute_uncertainty(cur_logits, num_classes);

        if (out_probabilities) {
            for (size_t k = 0; k < num_classes; ++k) {
                out_probabilities[i * num_classes + k] = res.probabilities[k];
            }
        }
        if (out_uncertainties) {
            out_uncertainties[i] = res.epistemic_uncertainty;
        }
        if (out_ood_flags) {
            out_ood_flags[i] = res.is_out_of_distribution ? 1 : 0;
        }
    }
}

} // namespace stv::nn
