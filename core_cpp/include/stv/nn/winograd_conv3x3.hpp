// core_cpp/include/stv/nn/winograd_conv3x3.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <algorithm>

namespace stv::nn::winograd {

/**
 * @brief SpaceTeknopoliVision C++20 SIMD Winograd F(2x2, 3x3) Minimal Convolution Engine.
 * Reduces multiplication complexity for 3x3 convolutions from 36 to 16 (55.5% arithmetic reduction)
 * using Cook-Toom polynomial interpolation and Chinese Remainder Theorem.
 */
class WinogradConv3x3Engine {
public:
    /**
     * @brief 1. Offline Kernel Transformation: U = G * g * G^T
     * Transforms [3 x 3] spatial filter into [4 x 4] (16 elements) Winograd frequency domain.
     * Evaluated once during .stvm model loading/quantization with zero inference cost!
     *
     * Transformation matrix G (4x3):
     * [ 1,    0,    0   ]
     * [ 0.5,  0.5,  0.5 ]
     * [ 0.5, -0.5,  0.5 ]
     * [ 0,    0,    1   ]
     *
     * @param g Spatial 3x3 filter [9 elements]
     * @param U Output 4x4 transformed filter [16 elements]
     */
    static void transform_kernel_3x3_to_4x4(
        const float* __restrict g,
        float* __restrict U
    ) noexcept;

    /**
     * @brief Precomputes and transforms all [C_out, C_in, 3, 3] weights to [C_out, C_in, 16] Winograd domain.
     */
    static std::vector<float> precompute_weights_winograd(
        const float* __restrict weights_3x3,
        int32_t out_channels,
        int32_t in_channels
    );

    /**
     * @brief 2. Multiplication-Free Input Tile Transformation: V = B^T * d * B
     * Transforms [4 x 4] spatial patch d into [4 x 4] Winograd domain V.
     * Contains zero floating-point multiplications (only 16 additions/subtractions!).
     *
     * Transformation matrix B^T (4x4):
     * [ 1,  0, -1,  0 ]
     * [ 0,  1,  1,  0 ]
     * [ 0, -1,  1,  0 ]
     * [ 0,  1,  0, -1 ]
     *
     * @param d Input 4x4 spatial patch [16 elements]
     * @param V Output 4x4 Winograd tile [16 elements]
     */
    static void transform_input_tile_4x4(
        const float d[16],
        float V[16]
    ) noexcept;

    /**
     * @brief 3. Multiplication-Free Output Inverse Transformation: Y = A^T * M * A + bias
     * Reconstructs [2 x 2] spatial output pixels Y from [4 x 4] accumulated Winograd product M.
     *
     * Transformation matrix A^T (2x4):
     * [ 1,  1,  1,  0 ]
     * [ 0,  1, -1, -1 ]
     *
     * @param M Accumulated 4x4 Winograd product [16 elements]
     * @param Y Output 2x2 spatial patch [4 elements]
     * @param bias_val Optional scalar bias to add
     */
    static void transform_output_tile_2x2(
        const float M[16],
        float Y[4],
        float bias_val = 0.0f
    ) noexcept;

    /**
     * @brief Multi-Channel Winograd F(2x2, 3x3) Forward Pass with Stride=1 and Padding=1.
     * Uses OpenMP tile-parallelism and SIMD Hadamard accumulations.
     *
     * @param input Input tensor [C_in, H, W]
     * @param U_weights Precomputed Winograd weights [C_out, C_in, 16]
     * @param bias Optional bias vector [C_out] (can be nullptr)
     * @param output Output tensor [C_out, H, W]
     * @param C_in Input channel count
     * @param C_out Output channel count
     * @param H Input height
     * @param W Input width
     */
    static void forward_winograd_f2x2_3x3(
        const float* __restrict input,
        const float* __restrict U_weights,
        const float* __restrict bias,
        float* __restrict output,
        int32_t C_in,
        int32_t C_out,
        int32_t H,
        int32_t W
    ) noexcept;
};

} // namespace stv::nn::winograd
