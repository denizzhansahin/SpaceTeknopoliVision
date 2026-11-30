#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>
#include <cmath>

namespace stv::cv {

/**
 * Lightweight single-precision complex number representation for spectral processing.
 */
struct ComplexF {
    float r{0.0f};
    float i{0.0f};

    constexpr ComplexF() noexcept = default;
    constexpr ComplexF(float real, float imag = 0.0f) noexcept : r(real), i(imag) {}

    [[nodiscard]] constexpr ComplexF operator+(const ComplexF& o) const noexcept {
        return {r + o.r, i + o.i};
    }
    [[nodiscard]] constexpr ComplexF operator-(const ComplexF& o) const noexcept {
        return {r - o.r, i - o.i};
    }
    [[nodiscard]] constexpr ComplexF operator*(const ComplexF& o) const noexcept {
        return {r * o.r - i * o.i, r * o.i + i * o.r};
    }
    [[nodiscard]] constexpr ComplexF operator*(float s) const noexcept {
        return {r * s, i * s};
    }
    [[nodiscard]] constexpr ComplexF conj() const noexcept {
        return {r, -i};
    }
    [[nodiscard]] inline float norm_sq() const noexcept {
        return r * r + i * i;
    }
    [[nodiscard]] inline float magnitude() const noexcept {
        return std::sqrt(norm_sq());
    }
};

/**
 * High-performance, zero-dependency 1D and 2D Cooley-Tukey Radix-2 Fast Fourier Transform engine.
 */
class FftEngine {
public:
    /**
     * Computes next power of 2 greater than or equal to n.
     */
    [[nodiscard]] static uint32_t next_power_of_two(uint32_t n) noexcept;

    /**
     * Checks if n is a power of 2.
     */
    [[nodiscard]] static bool is_power_of_two(uint32_t n) noexcept;

    /**
     * In-place 1D radix-2 Cooley-Tukey FFT. Length N must be a power of two.
     */
    static void fft_1d(ComplexF* data, int32_t n, bool inverse = false);

    /**
     * Computes 2D FFT of a complex 2D buffer of size width x height (must be powers of 2).
     */
    static void fft_2d(ComplexF* data, int32_t width, int32_t height, bool inverse = false);

    /**
     * Computes 2D FFT from a real input image, with automatic padding to power-of-two if needed.
     * Output complex grid has dimensions padded_w x padded_h.
     */
    static void forward_fft_real(
        const float* src,
        int32_t width,
        int32_t height,
        std::vector<ComplexF>& out_spectrum,
        int32_t& out_padded_w,
        int32_t& out_padded_h
    );

    /**
     * Computes 2D Inverse FFT and extracts the real spatial component.
     */
    static void inverse_fft_real(
        const ComplexF* spectrum,
        int32_t width,
        int32_t height,
        float* out_real
    );

    /**
     * Computes 2D Hann window coefficients w(x, y).
     */
    static void generate_hann_window(float* window, int32_t width, int32_t height);
};

} // namespace stv::cv
