#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace stv::core::hal {

struct NegativeGateStats {
    bool is_rejected;
    float max_logit;
    float max_probability;
    size_t active_candidates;
};

class SIMDNegativeGate {
public:
    /**
     * @brief Scans raw classification logits (pre-Sigmoid!) in SIMD vector registers.
     * Evaluates logit manifold against the mathematical inverse Sigmoid threshold:
     *   z_thresh = ln(prob_threshold / (1.0 - prob_threshold))
     * Bypasses expensive expf() or Sigmoid calls, detecting empty negative scenes in nanoseconds.
     * 
     * @param raw_logits Pointer to [count] floats (e.g. Q * K logits)
     * @param count Total number of logits (Q * K)
     * @param prob_threshold Target probability gate threshold (e.g. 0.05f)
     * @return NegativeGateStats with rejection decision, maximum logit, probability, and active candidates
     */
    static inline NegativeGateStats evaluate_logit_manifold(
        const float* __restrict raw_logits,
        size_t count,
        float prob_threshold = 0.05f
    ) noexcept {
        if (count == 0 || raw_logits == nullptr) {
            return NegativeGateStats{true, -30.0f, 0.0f, 0};
        }

        const float p_clamped = (prob_threshold <= 1e-6f) ? 1e-6f : ((prob_threshold >= 1.0f - 1e-6f) ? (1.0f - 1e-6f) : prob_threshold);
        const float logit_thresh = std::log(p_clamped / (1.0f - p_clamped));
        float global_max_logit = -30.0f;
        size_t active_count = 0;
        size_t i = 0;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        float32x4_t v_thresh = vdupq_n_f32(logit_thresh);
        float32x4_t v_max = vdupq_n_f32(-30.0f);
        uint32x4_t v_active_acc = vdupq_n_u32(0);
        uint32x4_t v_ones = vdupq_n_u32(1);

        for (; i + 4 <= count; i += 4) {
            float32x4_t v_val = vld1q_f32(raw_logits + i);
            v_max = vmaxq_f32(v_max, v_val);
            uint32x4_t v_mask = vcgtq_f32(v_val, v_thresh);
            v_active_acc = vaddq_u32(v_active_acc, vandq_u32(v_mask, v_ones));
        }

        // Horizontal reduction
        global_max_logit = vmaxvq_f32(v_max);
        active_count = vaddvq_u32(v_active_acc);

#elif defined(__AVX2__)
        __m256 v_thresh = _mm256_set1_ps(logit_thresh);
        __m256 v_max = _mm256_set1_ps(-30.0f);

        for (; i + 8 <= count; i += 8) {
            __m256 v_val = _mm256_loadu_ps(raw_logits + i);
            v_max = _mm256_max_ps(v_max, v_val);
            __m256 v_cmp = _mm256_cmp_ps(v_val, v_thresh, _CMP_GT_OQ);
            int mask = _mm256_movemask_ps(v_cmp);
            active_count += __builtin_popcount(static_cast<unsigned int>(mask));
        }

        alignas(32) float temp_max[8];
        _mm256_store_ps(temp_max, v_max);
        for (int k = 0; k < 8; ++k) {
            if (temp_max[k] > global_max_logit) {
                global_max_logit = temp_max[k];
            }
        }
#endif

        // Scalar Tail
        for (; i < count; ++i) {
            float val = raw_logits[i];
            if (val > global_max_logit) {
                global_max_logit = val;
            }
            if (val > logit_thresh) {
                active_count++;
            }
        }

        const bool rejected = (active_count == 0);
        // Numerically stable sigmoid: 1 / (1 + exp(-z))
        const float clamped_max = (global_max_logit < -25.0f) ? -25.0f : ((global_max_logit > 25.0f) ? 25.0f : global_max_logit);
        const float max_prob = 1.0f / (1.0f + std::exp(-clamped_max));

        return NegativeGateStats{
            rejected,
            global_max_logit,
            max_prob,
            active_count
        };
    }
};

} // namespace stv::core::hal
