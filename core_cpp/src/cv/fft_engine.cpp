#include "stv/cv/fft_engine.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>

namespace stv::cv {

namespace {
constexpr float TWO_PI_F = 6.28318530717958647692f;
} // namespace

uint32_t FftEngine::next_power_of_two(uint32_t n) noexcept {
    if (n <= 1) return 1;
    --n;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    return n + 1;
}

bool FftEngine::is_power_of_two(uint32_t n) noexcept {
    return (n > 0) && ((n & (n - 1)) == 0);
}

void FftEngine::fft_1d(ComplexF* data, int32_t n, bool inverse) {
    if (n <= 1 || !data) return;

    // Step 1: Bit-reversal permutation
    int32_t j = 0;
    for (int32_t i = 0; i < n - 1; ++i) {
        if (i < j) {
            std::swap(data[i], data[j]);
        }
        int32_t k = n >> 1;
        while (k <= j) {
            j -= k;
            k >>= 1;
        }
        j += k;
    }

    // Step 2: Radix-2 Cooley-Tukey butterfly stages
    const float sign = inverse ? 1.0f : -1.0f;

    for (int32_t len = 2; len <= n; len <<= 1) {
        const float angle = sign * TWO_PI_F / static_cast<float>(len);
        const ComplexF w_step(std::cos(angle), std::sin(angle));
        const int32_t half_len = len >> 1;

        for (int32_t i = 0; i < n; i += len) {
            ComplexF w(1.0f, 0.0f);
            for (int32_t k = 0; k < half_len; ++k) {
                const ComplexF u = data[i + k];
                const ComplexF v = data[i + k + half_len] * w;
                data[i + k] = u + v;
                data[i + k + half_len] = u - v;
                w = w * w_step;
            }
        }
    }

    // Normalization on inverse FFT
    if (inverse) {
        const float scale = 1.0f / static_cast<float>(n);
        for (int32_t i = 0; i < n; ++i) {
            data[i].r *= scale;
            data[i].i *= scale;
        }
    }
}

void FftEngine::fft_2d(ComplexF* data, int32_t width, int32_t height, bool inverse) {
    if (!data || width <= 0 || height <= 0) return;

    // Transform along rows
    for (int32_t y = 0; y < height; ++y) {
        fft_1d(data + (static_cast<size_t>(y) * width), width, inverse);
    }

    // Transform along columns
    std::vector<ComplexF> col_buf(height);
    for (int32_t x = 0; x < width; ++x) {
        for (int32_t y = 0; y < height; ++y) {
            col_buf[y] = data[static_cast<size_t>(y) * width + x];
        }
        fft_1d(col_buf.data(), height, inverse);
        for (int32_t y = 0; y < height; ++y) {
            data[static_cast<size_t>(y) * width + x] = col_buf[y];
        }
    }
}

void FftEngine::forward_fft_real(
    const float* src,
    int32_t width,
    int32_t height,
    std::vector<ComplexF>& out_spectrum,
    int32_t& out_padded_w,
    int32_t& out_padded_h
) {
    if (!src || width <= 0 || height <= 0) return;

    out_padded_w = static_cast<int32_t>(next_power_of_two(static_cast<uint32_t>(width)));
    out_padded_h = static_cast<int32_t>(next_power_of_two(static_cast<uint32_t>(height)));

    const size_t total_elements = static_cast<size_t>(out_padded_w) * out_padded_h;
    out_spectrum.assign(total_elements, ComplexF(0.0f, 0.0f));

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            out_spectrum[static_cast<size_t>(y) * out_padded_w + x].r = src[y * width + x];
        }
    }

    fft_2d(out_spectrum.data(), out_padded_w, out_padded_h, false);
}

void FftEngine::inverse_fft_real(
    const ComplexF* spectrum,
    int32_t width,
    int32_t height,
    float* out_real
) {
    if (!spectrum || !out_real || width <= 0 || height <= 0) return;

    std::vector<ComplexF> grid(spectrum, spectrum + (static_cast<size_t>(width) * height));
    fft_2d(grid.data(), width, height, true);

    for (size_t i = 0; i < grid.size(); ++i) {
        out_real[i] = grid[i].r;
    }
}

void FftEngine::generate_hann_window(float* window, int32_t width, int32_t height) {
    if (!window || width <= 0 || height <= 0) return;

    std::vector<float> wx(width, 1.0f);
    std::vector<float> wy(height, 1.0f);

    if (width > 1) {
        for (int32_t x = 0; x < width; ++x) {
            wx[x] = 0.5f * (1.0f - std::cos(TWO_PI_F * static_cast<float>(x) / static_cast<float>(width - 1)));
        }
    }
    if (height > 1) {
        for (int32_t y = 0; y < height; ++y) {
            wy[y] = 0.5f * (1.0f - std::cos(TWO_PI_F * static_cast<float>(y) / static_cast<float>(height - 1)));
        }
    }

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            window[y * width + x] = wx[x] * wy[y];
        }
    }
}

} // namespace stv::cv
