#include "stv/cv/phase_correlator.hpp"
#include "stv/cv/fft_engine.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace stv::cv {

PhaseCorrelationResult PhaseCorrelator::estimate(
    const float* a,
    const float* b,
    int32_t width,
    int32_t height,
    const PhaseCorrelationParams& params
) {
    PhaseCorrelationResult res;
    if (!a || !b || width <= 0 || height <= 0) {
        return res;
    }

    const size_t total_pix = static_cast<size_t>(width) * height;

    // Check for flat / degenerate fields
    float sum_a = 0.0f, sum_b = 0.0f;
    for (size_t i = 0; i < total_pix; ++i) {
        sum_a += a[i];
        sum_b += b[i];
    }
    const float mean_a = sum_a / static_cast<float>(total_pix);
    const float mean_b = sum_b / static_cast<float>(total_pix);

    float var_a = 0.0f, var_b = 0.0f;
    for (size_t i = 0; i < total_pix; ++i) {
        const float da = a[i] - mean_a;
        const float db = b[i] - mean_b;
        var_a += da * da;
        var_b += db * db;
    }
    if (var_a < 1e-6f || var_b < 1e-6f) {
        // Degenerate blank field: cannot determine phase correlation
        return res;
    }

    // Determine optimal power-of-two grid
    const int32_t pw = static_cast<int32_t>(FftEngine::next_power_of_two(static_cast<uint32_t>(width)));
    const int32_t ph = static_cast<int32_t>(FftEngine::next_power_of_two(static_cast<uint32_t>(height)));
    const size_t total_padded = static_cast<size_t>(pw) * ph;

    std::vector<ComplexF> buf_a(total_padded, ComplexF(0.0f, 0.0f));
    std::vector<ComplexF> buf_b(total_padded, ComplexF(0.0f, 0.0f));

    // Optional 2D Hann window
    std::vector<float> hann;
    if (params.use_hann_window) {
        hann.resize(total_pix);
        FftEngine::generate_hann_window(hann.data(), width, height);
    }

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const size_t in_idx = static_cast<size_t>(y) * width + x;
            const size_t pad_idx = static_cast<size_t>(y) * pw + x;

            float val_a = a[in_idx];
            float val_b = b[in_idx];

            if (params.subtract_mean) {
                val_a -= mean_a;
                val_b -= mean_b;
            }
            if (params.use_hann_window) {
                val_a *= hann[in_idx];
                val_b *= hann[in_idx];
            }

            buf_a[pad_idx].r = val_a;
            buf_b[pad_idx].r = val_b;
        }
    }

    // 2D Forward FFT
    FftEngine::fft_2d(buf_a.data(), pw, ph, false);
    FftEngine::fft_2d(buf_b.data(), pw, ph, false);

    // Cross-power spectrum: R(u, v) = (Fa * conj(Fb)) / (|Fa * conj(Fb)| + eps)
    std::vector<ComplexF> cps(total_padded);
    for (size_t i = 0; i < total_padded; ++i) {
        const ComplexF prod = buf_b[i] * buf_a[i].conj();
        const float mag = prod.magnitude();
        const float inv_denom = 1.0f / (mag + params.epsilon);
        cps[i] = prod * inv_denom;
    }

    // 2D Inverse FFT of normalized cross-power spectrum
    FftEngine::fft_2d(cps.data(), pw, ph, true);

    // Find maximum correlation peak location in spatial domain
    int32_t peak_x = 0;
    int32_t peak_y = 0;
    float max_peak = -1e9f;

    for (int32_t y = 0; y < ph; ++y) {
        for (int32_t x = 0; x < pw; ++x) {
            const float val = cps[static_cast<size_t>(y) * pw + x].r;
            if (val > max_peak) {
                max_peak = val;
                peak_x = x;
                peak_y = y;
            }
        }
    }

    // Convert circular FFT coordinates to signed translation
    float dx = (peak_x > pw / 2) ? static_cast<float>(peak_x - pw) : static_cast<float>(peak_x);
    float dy = (peak_y > ph / 2) ? static_cast<float>(peak_y - ph) : static_cast<float>(peak_y);

    // Subpixel refinement using 2D parabolic fit around peak
    if (params.subpixel && max_peak > 0.0f) {
        auto at_wrap = [&](int32_t px, int32_t py) -> float {
            const int32_t wx = (px % pw + pw) % pw;
            const int32_t wy = (py % ph + ph) % ph;
            return cps[static_cast<size_t>(wy) * pw + wx].r;
        };

        const float c_center = max_peak;
        const float c_left   = at_wrap(peak_x - 1, peak_y);
        const float c_right  = at_wrap(peak_x + 1, peak_y);
        const float c_top    = at_wrap(peak_x, peak_y - 1);
        const float c_bottom = at_wrap(peak_x, peak_y + 1);

        const float denom_x = 2.0f * (c_left - 2.0f * c_center + c_right);
        if (std::abs(denom_x) > 1e-6f) {
            const float delta_x = (c_left - c_right) / denom_x;
            dx += std::clamp(delta_x, -0.5f, 0.5f);
        }

        const float denom_y = 2.0f * (c_top - 2.0f * c_center + c_bottom);
        if (std::abs(denom_y) > 1e-6f) {
            const float delta_y = (c_top - c_bottom) / denom_y;
            dy += std::clamp(delta_y, -0.5f, 0.5f);
        }
    }

    res.shift_x = dx;
    res.shift_y = dy;
    res.response = std::clamp(max_peak, 0.0f, 1.0f);
    return res;
}

PhaseCorrelationResult PhaseCorrelator::estimate(
    const ImageView<const float>& a,
    const ImageView<const float>& b,
    const PhaseCorrelationParams& params
) {
    if (a.empty() || b.empty() || a.width != b.width || a.height != b.height) {
        return {};
    }
    return estimate(a.data, b.data, a.width, a.height, params);
}

PhaseCorrelationResult PhaseCorrelator::estimate(
    const uint8_t* a,
    const uint8_t* b,
    int32_t width,
    int32_t height,
    const PhaseCorrelationParams& params
) {
    if (!a || !b || width <= 0 || height <= 0) {
        return {};
    }

    const size_t total_pix = static_cast<size_t>(width) * height;
    std::vector<float> fa(total_pix);
    std::vector<float> fb(total_pix);

    for (size_t i = 0; i < total_pix; ++i) {
        fa[i] = static_cast<float>(a[i]);
        fb[i] = static_cast<float>(b[i]);
    }

    return estimate(fa.data(), fb.data(), width, height, params);
}

} // namespace stv::cv
