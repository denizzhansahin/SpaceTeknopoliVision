#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>

namespace stv::nn::quantization {

/**
 * @brief Forward pass for Straight-Through Estimator (STE) FakeQuantize operator used in QAT.
 * Computes: x_fake = (clamp(round(x / s) + z, qmin, qmax) - z) * s
 */
inline void fake_quantize_forward(
    const float* __restrict src,
    float* __restrict dst,
    size_t count,
    float scale,
    int32_t zero_point = 0,
    int32_t qmin = -128,
    int32_t qmax = 127
) noexcept {
    if (!src || !dst || count == 0) return;
    const float inv_scale = 1.0f / std::max(scale, 1e-12f);
    const float f_zp = static_cast<float>(zero_point);
    const float f_qmin = static_cast<float>(qmin);
    const float f_qmax = static_cast<float>(qmax);

    for (size_t i = 0; i < count; ++i) {
        float q = std::round(src[i] * inv_scale) + f_zp;
        float clamped_q = std::clamp(q, f_qmin, f_qmax);
        dst[i] = (clamped_q - f_zp) * scale;
    }
}

} // namespace stv::nn::quantization
