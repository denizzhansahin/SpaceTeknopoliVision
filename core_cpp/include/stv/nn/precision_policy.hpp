#pragma once

#include <cstddef>
#include <cmath>
#include <cstdint>
#include <string>
#include <algorithm>

namespace stv::nn {

/**
 * @brief Formal execution precision enumeration.
 */
enum class PrecisionMode : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    INT8 = 3
};

/**
 * @brief Human-readable string representation of precision mode.
 */
inline std::string precision_mode_name(PrecisionMode mode) noexcept {
    switch (mode) {
        case PrecisionMode::FP32: return "FP32";
        case PrecisionMode::FP16: return "FP16";
        case PrecisionMode::BF16: return "BF16";
        case PrecisionMode::INT8: return "INT8";
        default: return "Unknown";
    }
}

/**
 * @brief Dynamic gradient scaler state tracking scale factor, growth, and backoff.
 * Conforms to Plan 18 Section 5.5.
 */
struct GradScalerState {
    float scale{65536.0f};           // Initial loss scale factor (2^16)
    float growth_factor{2.0f};       // Factor multiplied on successful intervals
    float backoff_factor{0.5f};      // Factor multiplied on inf/nan detection
    uint32_t growth_interval{2000};  // Consecutive successful steps before scale growth
    uint32_t successful_steps{0};    // Counter for successful steps
    uint32_t skipped_steps{0};       // Counter for steps skipped due to inf/nan

    /**
     * @brief Updates scale state based on whether non-finite gradients were observed.
     * @param has_inf_or_nan True if gradient array contained NaN or Inf.
     * @return True if gradient was finite (step permitted), False if skipped.
     */
    bool update(bool has_inf_or_nan) noexcept {
        if (has_inf_or_nan) {
            scale = std::max(1.0f, scale * backoff_factor);
            successful_steps = 0;
            skipped_steps++;
            return false;
        }

        successful_steps++;
        if (successful_steps >= growth_interval) {
            scale *= growth_factor;
            successful_steps = 0;
        }
        return true;
    }
};

/**
 * @brief Scans raw gradient float buffer for NaN or Inf.
 */
class FiniteGradientChecker {
public:
    /**
     * @brief Checks if a buffer contains any non-finite values (NaN or Inf).
     * @param grads Pointer to gradient float array.
     * @param n Number of gradient elements.
     * @param out_first_invalid_idx Optional output pointer to store index of first invalid element.
     * @return True if all values are finite, False if any NaN or Inf was found.
     */
    static bool is_finite(const float* grads, size_t n, size_t* out_first_invalid_idx = nullptr) noexcept {
        if (!grads || n == 0) return true;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(grads[i]) || std::isinf(grads[i])) {
                if (out_first_invalid_idx) {
                    *out_first_invalid_idx = i;
                }
                return false;
            }
        }
        return true;
    }
};

} // namespace stv::nn
