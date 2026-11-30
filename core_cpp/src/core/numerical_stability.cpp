// core_cpp/src/core/numerical_stability.cpp
#include "stv/core/numerical_stability.hpp"
#include <cstring>
#include <cmath>
#include <algorithm>

#if defined(__aarch64__)
    #include <arm_neon.h>
#elif defined(__AVX2__)
    #include <immintrin.h>
#endif

namespace stv::core {

float NumericalStability::safe_log_sum_exp(const float* x, size_t n) noexcept {
    if (!x || n == 0) {
        return -std::numeric_limits<float>::infinity();
    }
    if (n == 1) {
        return x[0];
    }

    // Maksimum değeri bul (overflow'u engellemek için)
    float max_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(x[i]) && x[i] > max_val) {
            max_val = x[i];
        }
    }

    if (std::isinf(max_val) && max_val < 0.0f) {
        return -std::numeric_limits<float>::infinity();
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(x[i])) {
            sum += std::exp(static_cast<double>(x[i]) - static_cast<double>(max_val));
        }
    }

    if (sum <= 0.0) {
        return max_val;
    }

    return static_cast<float>(static_cast<double>(max_val) + std::log(sum));
}

void NumericalStability::safe_softmax(const float* x, float* out, size_t n) noexcept {
    if (!x || !out || n == 0) return;

    if (n == 1) {
        out[0] = 1.0f;
        return;
    }

    float max_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(x[i]) && x[i] > max_val) {
            max_val = x[i];
        }
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(x[i])) {
            out[i] = 0.0f;
        } else {
            float exp_val = std::exp(x[i] - max_val);
            out[i] = exp_val;
            sum += static_cast<double>(exp_val);
        }
    }

    if (sum > 0.0) {
        const double inv_sum = 1.0 / sum;
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<float>(static_cast<double>(out[i]) * inv_sum);
        }
    } else {
        const float uniform = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = uniform;
        }
    }
}

bool NumericalStability::has_nan_or_inf(const float* data, size_t count) noexcept {
    if (!data || count == 0) return false;

    size_t i = 0;

#if defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000);
    for (; i + 4 <= count; i += 4) {
        uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(data + i));
        uint32x4_t masked = vandq_u32(bits, exp_mask);
        uint32x4_t cmp = vceqq_u32(masked, exp_mask);
        if (vmaxvq_u32(cmp) != 0) {
            return true; // NaN veya Inf tespit edildi
        }
    }
#elif defined(__AVX2__)
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    for (; i + 8 <= count; i += 8) {
        __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(data + i));
        __m256i masked = _mm256_and_si256(bits, exp_mask);
        __m256i cmp = _mm256_cmpeq_epi32(masked, exp_mask);
        if (_mm256_movemask_epi8(cmp) != 0) {
            return true;
        }
    }
#endif

    // Skaler kuyruk
    for (; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &data[i], sizeof(float));
        if ((bits & 0x7F800000) == 0x7F800000) {
            return true;
        }
    }

    return false;
}

size_t NumericalStability::sanitize_floats(float* data, size_t count, float fallback_val) noexcept {
    if (!data || count == 0) return 0;

    size_t modified = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &data[i], sizeof(float));
        if ((bits & 0x7F800000) == 0x7F800000) {
            data[i] = fallback_val;
            modified++;
        }
    }
    return modified;
}

void NumericalStability::scalar_vector_fma(
    float* dst,
    const float* a,
    const float* b,
    size_t count
) noexcept {
    if (!dst || !a || !b) return;
    for (size_t i = 0; i < count; ++i) {
        dst[i] += a[i] * b[i];
    }
}

void NumericalStability::scalar_rmsnorm(
    const float* x,
    const float* gamma,
    float* y,
    size_t dim,
    float eps
) noexcept {
    if (!x || !gamma || !y || dim == 0) return;

    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }

    const double mean_sq = sum_sq / static_cast<double>(dim);
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(mean_sq + static_cast<double>(eps)));

    for (size_t i = 0; i < dim; ++i) {
        y[i] = x[i] * inv_rms * gamma[i];
    }
}

} // namespace stv::core
