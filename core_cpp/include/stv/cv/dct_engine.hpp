#pragma once

#include "stv/cv/types.hpp"
#include <vector>
#include <cstdint>

namespace stv::cv {

/**
 * High-performance 2D Discrete Cosine Transform (DCT-II) and Inverse DCT (IDCT-III) Engine.
 * Features orthonormal scaling, exact Parseval energy conservation, and block-based transformation.
 */
class DctEngine {
public:
    /**
     * Computes orthonormal 1D DCT-II basis matrix of size N x N.
     * C[k, n] = alpha_k * cos(pi * (2n + 1) * k / (2N))
     */
    [[nodiscard]] static std::vector<float> compute_dct_basis(int32_t n, bool orthonormal = true);

    /**
     * Computes full 2D forward DCT-II of an image buffer.
     * Dimensions width and height can be arbitrary positive integers.
     */
    static void dct_2d(
        const float* src,
        float* dst,
        int32_t width,
        int32_t height,
        bool orthonormal = true
    );

    /**
     * Computes full 2D inverse DCT-III of a transform coefficient buffer.
     */
    static void idct_2d(
        const float* src,
        float* dst,
        int32_t width,
        int32_t height,
        bool orthonormal = true
    );

    /**
     * Block-based 2D forward DCT-II (e.g. 8x8 or 16x16 blocks).
     */
    static void block_dct_2d(
        const float* src,
        float* dst,
        int32_t width,
        int32_t height,
        int32_t block_size = 8,
        bool orthonormal = true
    );

    /**
     * Block-based 2D inverse DCT-III.
     */
    static void block_idct_2d(
        const float* src,
        float* dst,
        int32_t width,
        int32_t height,
        int32_t block_size = 8,
        bool orthonormal = true
    );
};

// Standalone functional wrappers
inline void forward_dct_2d(const float* src, float* dst, int32_t w, int32_t h, bool ortho = true) {
    DctEngine::dct_2d(src, dst, w, h, ortho);
}

inline void inverse_dct_2d(const float* src, float* dst, int32_t w, int32_t h, bool ortho = true) {
    DctEngine::idct_2d(src, dst, w, h, ortho);
}

} // namespace stv::cv
