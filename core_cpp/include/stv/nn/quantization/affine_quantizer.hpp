#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>

namespace stv::nn::quantization {

/**
 * @brief Parameters for affine uniform quantization: q = clamp(round(x / s) + z, qmin, qmax).
 */
struct AffineQuantParams {
    float scale{1.0f};
    int32_t zero_point{0};
    int32_t qmin{-128};
    int32_t qmax{127};
    bool is_symmetric{true};

    [[nodiscard]] bool is_valid() const noexcept {
        return scale > 1e-12f && qmin < qmax && zero_point >= qmin && zero_point <= qmax;
    }
};

/**
 * @brief Calibrates symmetric signed INT8 affine quantization scale from data buffer.
 */
inline AffineQuantParams calibrate_symmetric_int8(const float* data, size_t count) noexcept {
    AffineQuantParams params;
    params.is_symmetric = true;
    params.zero_point = 0;
    params.qmin = -128;
    params.qmax = 127;

    if (!data || count == 0) {
        return params;
    }

    float max_abs = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::abs(data[i]));
    }

    float threshold = std::max(max_abs, 1e-7f);
    params.scale = threshold / 127.0f;
    return params;
}

/**
 * @brief Calibrates asymmetric signed INT8 affine quantization scale and zero point.
 */
inline AffineQuantParams calibrate_asymmetric_int8(const float* data, size_t count) noexcept {
    AffineQuantParams params;
    params.is_symmetric = false;
    params.qmin = -128;
    params.qmax = 127;

    if (!data || count == 0) {
        return params;
    }

    float min_val = data[0];
    float max_val = data[0];
    for (size_t i = 1; i < count; ++i) {
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }

    // Ensure range includes zero
    min_val = std::min(min_val, 0.0f);
    max_val = std::max(max_val, 0.0f);

    float range = std::max(max_val - min_val, 1e-7f);
    params.scale = range / 255.0f;
    float zp = -128.0f - std::round(min_val / params.scale);
    params.zero_point = static_cast<int32_t>(std::clamp(zp, -128.0f, 127.0f));

    return params;
}

/**
 * @brief Bit-accurate affine quantization: q = clamp(round(x / s) + z, qmin, qmax)
 */
inline void quantize_affine(
    const float* __restrict src,
    int8_t* __restrict dst,
    size_t count,
    const AffineQuantParams& params
) noexcept {
    if (!src || !dst || count == 0) return;
    const float inv_scale = 1.0f / std::max(params.scale, 1e-12f);
    const float f_zp = static_cast<float>(params.zero_point);
    const float f_qmin = static_cast<float>(params.qmin);
    const float f_qmax = static_cast<float>(params.qmax);

    for (size_t i = 0; i < count; ++i) {
        float q = std::round(src[i] * inv_scale) + f_zp;
        dst[i] = static_cast<int8_t>(std::clamp(q, f_qmin, f_qmax));
    }
}

/**
 * @brief Bit-accurate affine dequantization: x_hat = (q - z) * s
 */
inline void dequantize_affine(
    const int8_t* __restrict src,
    float* __restrict dst,
    size_t count,
    const AffineQuantParams& params
) noexcept {
    if (!src || !dst || count == 0) return;
    const float s = params.scale;
    const int32_t zp = params.zero_point;

    for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(static_cast<int32_t>(src[i]) - zp) * s;
    }
}

} // namespace stv::nn::quantization
