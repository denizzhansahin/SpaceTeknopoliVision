// core_cpp/src/hal/cpu/negative_gate.cpp
#include "stv/hal/negative_gate.hpp"

namespace stv::core::hal {

// Explicit instantiation / non-inline anchor for SIMDNegativeGate
NegativeGateStats evaluate_negative_gate(
    const float* raw_logits,
    size_t count,
    float prob_threshold
) noexcept {
    return SIMDNegativeGate::evaluate_logit_manifold(raw_logits, count, prob_threshold);
}

} // namespace stv::core::hal

// C-compatible ABI exports for external FFI / Python bindings
extern "C" {

int stv_negative_gate_evaluate(
    const float* raw_logits,
    size_t count,
    float prob_threshold,
    int* out_is_rejected,
    float* out_max_logit,
    float* out_max_prob,
    size_t* out_active_candidates
) {
    if (!raw_logits) {
        return -1;
    }

    auto stats = stv::core::hal::SIMDNegativeGate::evaluate_logit_manifold(
        raw_logits, count, prob_threshold
    );

    if (out_is_rejected) *out_is_rejected = stats.is_rejected ? 1 : 0;
    if (out_max_logit) *out_max_logit = stats.max_logit;
    if (out_max_prob) *out_max_prob = stats.max_probability;
    if (out_active_candidates) *out_active_candidates = stats.active_candidates;

    return 0;
}

}
