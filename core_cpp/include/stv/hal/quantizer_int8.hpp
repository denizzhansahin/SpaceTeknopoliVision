// core_cpp/include/stv/hal/quantizer_int8.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>

namespace stv::hal {

struct QuantizationParams {
    float scale = 1.0f;
    int32_t zero_point = 0; // 0 for symmetric quantization
    float threshold = 0.0f;
};

/**
 * @brief Symmetric Post-Training INT8 Quantizer with KL-Divergence calibration.
 */
class INT8Quantizer {
public:
    /**
     * @brief Computes scale using maximum absolute value (MinMax calibration).
     */
    static QuantizationParams calibrate_minmax(const float* data, size_t count) noexcept {
        QuantizationParams params;
        if (count == 0) return params;

        float max_val = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            max_val = std::max(max_val, std::abs(data[i]));
        }

        params.threshold = std::max(max_val, 1e-7f);
        params.scale = params.threshold / 127.0f;
        params.zero_point = 0;
        return params;
    }

    /**
     * @brief Computes optimal scale using Kullback-Leibler (KL) Divergence histogram thresholding.
     * Minimizes D_KL(P || Q) to prevent saturation clipping distortion.
     */
    static QuantizationParams calibrate_kl_divergence(
        const float* data,
        size_t count,
        size_t num_bins = 2048,
        size_t num_quant_bins = 128
    ) {
        QuantizationParams params;
        if (count == 0) return params;

        float max_val = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            max_val = std::max(max_val, std::abs(data[i]));
        }

        if (max_val < 1e-7f) {
            params.threshold = 1e-7f;
            params.scale = 1e-7f / 127.0f;
            params.zero_point = 0;
            return params;
        }

        // 1. Build histogram of absolute values
        std::vector<float> hist(num_bins, 0.0f);
        const float bin_width = max_val / static_cast<float>(num_bins);

        for (size_t i = 0; i < count; ++i) {
            const float val = std::abs(data[i]);
            size_t bin_idx = std::min(num_bins - 1, static_cast<size_t>(val / bin_width));
            hist[bin_idx] += 1.0f;
        }

        // 2. Search for optimal threshold minimizing KL divergence
        double min_kl = std::numeric_limits<double>::infinity();
        size_t best_threshold_bin = num_bins - 1;

        const size_t start_T = std::max(num_quant_bins + 1, static_cast<size_t>(num_bins * 0.7));
        for (size_t T = start_T; T < num_bins; ++T) {
            // Reference distribution P: slice [0 .. T-1], with tail accumulated into bin T-1
            std::vector<double> P(T, 0.0);
            for (size_t i = 0; i < T; ++i) {
                P[i] = hist[i];
            }
            for (size_t i = T; i < num_bins; ++i) {
                P[T - 1] += hist[i];
            }

            // Quantized distribution Q: quantize P into num_quant_bins and expand back
            std::vector<double> Q(T, 0.0);
            const double bins_per_quant = static_cast<double>(T) / static_cast<double>(num_quant_bins);

            for (size_t q = 0; q < num_quant_bins; ++q) {
                const size_t start_idx = static_cast<size_t>(q * bins_per_quant);
                const size_t end_idx = std::min(T, static_cast<size_t>((q + 1) * bins_per_quant));

                double sum = 0.0;
                size_t count_non_zero = 0;
                for (size_t i = start_idx; i < end_idx; ++i) {
                    sum += P[i];
                    if (P[i] > 0.0) count_non_zero++;
                }

                if (count_non_zero > 0) {
                    const double val_to_distribute = sum / static_cast<double>(count_non_zero);
                    for (size_t i = start_idx; i < end_idx; ++i) {
                        if (P[i] > 0.0) {
                            Q[i] = val_to_distribute;
                        }
                    }
                }
            }

            // Normalize P and Q to probability distributions
            double sum_P = 0.0;
            double sum_Q = 0.0;
            for (size_t i = 0; i < T; ++i) {
                sum_P += P[i];
                sum_Q += Q[i];
            }

            if (sum_P < 1e-9 || sum_Q < 1e-9) continue;

            const double inv_sum_P = 1.0 / sum_P;
            const double inv_sum_Q = 1.0 / sum_Q;

            double kl = 0.0;
            constexpr double eps = 1e-9;
            for (size_t i = 0; i < T; ++i) {
                const double p = P[i] * inv_sum_P;
                const double q = Q[i] * inv_sum_Q;
                if (p > 0.0) {
                    kl += p * std::log((p + eps) / (q + eps));
                }
            }

            if (kl < min_kl) {
                min_kl = kl;
                best_threshold_bin = T;
            }
        }

        params.threshold = (static_cast<float>(best_threshold_bin) + 0.5f) * bin_width;
        params.scale = params.threshold / 127.0f;
        params.zero_point = 0;
        return params;
    }

    /**
     * @brief Quantizes Float32 buffer to INT8: q = clamp(round(x / s), -128, 127)
     */
    static void quantize_f32_to_int8(
        const float* __restrict src,
        int8_t* __restrict dst,
        size_t count,
        float scale
    ) noexcept {
        const float inv_scale = 1.0f / std::max(scale, 1e-9f);
        for (size_t i = 0; i < count; ++i) {
            float val = std::round(src[i] * inv_scale);
            dst[i] = static_cast<int8_t>(std::clamp(val, -128.0f, 127.0f));
        }
    }

    /**
     * @brief Dequantizes INT8 buffer to Float32: x = q * s
     */
    static void dequantize_int8_to_f32(
        const int8_t* __restrict src,
        float* __restrict dst,
        size_t count,
        float scale
    ) noexcept {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<float>(src[i]) * scale;
        }
    }
};

} // namespace stv::hal
