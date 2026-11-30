#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>

namespace stv::nn {

struct EvidentialResult {
    std::vector<float> probabilities; // [K] - Expected class probabilities p_k = alpha_k / S
    std::vector<float> variances;     // [K] - Class variances sigma_k^2
    float epistemic_uncertainty;      // Epistemic uncertainty mass u = K / S in [0, 1]
    float evidence_sum;               // Total evidence S = sum(alpha_k)
    int32_t predicted_class;          // Class with highest expected probability
    bool is_out_of_distribution;      // True if epistemic_uncertainty >= ood_threshold
};

class EvidentialUncertaintyEngine {
public:
    explicit EvidentialUncertaintyEngine(float ood_threshold = 0.35f);
    ~EvidentialUncertaintyEngine() = default;

    // Pure C++20 LibTorch-Free Single Object Prediction
    EvidentialResult compute_uncertainty(
        const float* logits,
        size_t num_classes
    ) const noexcept;

    // Batch Uncertainty Computation for Multiple Detections
    void compute_batch_uncertainty(
        const float* logits_batch,
        size_t num_objects,
        size_t num_classes,
        float* out_probabilities,
        float* out_uncertainties,
        uint8_t* out_ood_flags
    ) const noexcept;

    void set_ood_threshold(float thresh) noexcept { ood_threshold_ = thresh; }
    float get_ood_threshold() const noexcept { return ood_threshold_; }

private:
    float ood_threshold_{0.35f};

    // Numerically stable Softplus: log(1 + exp(z))
    static inline float stable_softplus(float z) noexcept {
        if (z > 20.0f) return z;
        if (z < -20.0f) return std::exp(z);
        return std::log1p(std::exp(z));
    }
};

} // namespace stv::nn
