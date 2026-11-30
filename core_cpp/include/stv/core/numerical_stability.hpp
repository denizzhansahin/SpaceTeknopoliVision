// core_cpp/include/stv/core/numerical_stability.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>

namespace stv::core {

class NumericalStability {
public:
    // Sıfıra bölme koruması: payda |denom| < eps ise işaretli eps kullanılır
    static constexpr float safe_div(float num, float denom, float eps = 1e-7f) noexcept {
        if (std::abs(denom) < eps) {
            denom = (denom >= 0.0f) ? eps : -eps;
        }
        return num / denom;
    }

    // Negatif karekök koruması: val < eps ise eps kullanılır
    static inline float safe_sqrt(float val, float eps = 0.0f) noexcept {
        return std::sqrt(std::max(val, eps));
    }

    // Sıfır/negatif logaritma koruması: val < eps ise eps kullanılır
    static inline float safe_log(float val, float eps = 1e-12f) noexcept {
        return std::log(std::max(val, eps));
    }

    // Değeri [min_val, max_val] aralığına güvenle kıstırır
    template <typename T>
    static constexpr T clamp(T val, T min_val, T max_val) noexcept {
        return (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
    }

    // Sayısal kararlı Log-Sum-Exp: LSE(x) = m + log(sum(exp(x_i - m)))
    static float safe_log_sum_exp(const float* x, size_t n) noexcept;

    // Sayısal kararlı Softmax: e_i = exp(x_i - m), out_i = e_i / sum(e)
    static void safe_softmax(const float* x, float* out, size_t n) noexcept;

    // NaN veya Inf tespiti (SIMD & Skaler)
    static bool has_nan_or_inf(const float* data, size_t count) noexcept;

    // NaN veya Inf değerlerini fallback değeriyle in-place temizler
    static size_t sanitize_floats(float* data, size_t count, float fallback_val = 0.0f) noexcept;

    // SIMD çekirdekleri için altın skaler referanslar (Parite testi için)
    static void scalar_vector_fma(
        float* dst,
        const float* a,
        const float* b,
        size_t count
    ) noexcept;

    static void scalar_rmsnorm(
        const float* x,
        const float* gamma,
        float* y,
        size_t dim,
        float eps = 1e-5f
    ) noexcept;
};

} // namespace stv::core
