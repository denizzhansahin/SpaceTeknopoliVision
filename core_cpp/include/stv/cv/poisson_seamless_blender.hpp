#pragma once

#include <cstdint>

namespace stv::cv {

enum class BlendMode {
    NORMAL, // Standard Poisson seamless cloning (Laplacian of source)
    MIXED   // Mixed gradients (picks maximum magnitude between source and target)
};

/**
 * Poisson Seamless Image Cloning via Red-Black Successive Over-Relaxation (SOR):
 * Solves:
 *   Delta f = div(v)  in Omega
 *   f = I_target      on dOmega (Dirichlet boundary)
 *
 * Parameters:
 *   src: source image (sw x sh), channels = 1 or 3 (interleaved).
 *   mask: binary mask (sw x sh), uint8 (values > 128 considered inside Omega).
 *   dst: target canvas (dw x dh), channels = 1 or 3 (interleaved).
 *   out: blended output canvas (dw x dh), channels = 1 or 3.
 *   offset_x, offset_y: coordinate in dst where top-left of src/mask is placed.
 *   channels: 1 (grayscale) or 3 (RGB/BGR).
 *   mode: BlendMode::NORMAL or BlendMode::MIXED.
 *   max_iters: maximum SOR iterations (default: 40).
 *   omega: over-relaxation factor (default: 1.85f).
 */
void blend_poisson_seamless(
    const uint8_t* src, int32_t sw, int32_t sh,
    const uint8_t* mask,
    const uint8_t* dst, int32_t dw, int32_t dh,
    uint8_t* out,
    int32_t offset_x, int32_t offset_y,
    int32_t channels = 3,
    BlendMode mode = BlendMode::NORMAL,
    int32_t max_iters = 40,
    float omega = 1.85f
);

} // namespace stv::cv
