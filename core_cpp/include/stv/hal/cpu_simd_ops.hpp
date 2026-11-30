// core_cpp/include/stv/hal/cpu_simd_ops.hpp
#pragma once

#include <cstdint>
#include <cstddef>

namespace stv::hal::cpu {

/**
 * @brief Winograd F(2x2, 3x3) Filter Transform: U = G * g * G^T
 * @param g 3x3 filter kernel in row-major order [3x3]
 * @param U 4x4 transformed filter in row-major order [4x4]
 */
void winograd_filter_transform_2x2_3x3(const float* __restrict g, float* __restrict U) noexcept;

/**
 * @brief Winograd F(2x2, 3x3) Data Transform: V = B^T * d * B
 * @param d 4x4 input data patch in row-major order [4x4]
 * @param V 4x4 transformed data in row-major order [4x4]
 */
void winograd_data_transform_2x2_3x3(const float* __restrict d, float* __restrict V) noexcept;

/**
 * @brief Winograd F(2x2, 3x3) Output Transform: Y = A^T * M * A
 * @param M 4x4 elementwise product (U (*) V) in row-major order [4x4]
 * @param Y 2x2 output patch in row-major order [2x2]
 */
void winograd_output_transform_2x2_3x3(const float* __restrict M, float* __restrict Y) noexcept;

/**
 * @brief End-to-End Winograd F(2x2, 3x3) Patch Convolution.
 * Produces 2x2 output from 4x4 input and 3x3 kernel using only 16 multiplications (vs 36).
 */
void winograd_conv2d_patch_2x2_3x3(
    const float* __restrict d_4x4,
    const float* __restrict g_3x3,
    float* __restrict y_2x2
) noexcept;

/**
 * @brief Direct 2D Patch Convolution (Reference implementation for validation).
 */
void direct_conv2d_patch_2x2_3x3(
    const float* __restrict d_4x4,
    const float* __restrict g_3x3,
    float* __restrict y_2x2
) noexcept;

/**
 * @brief SIMD-accelerated Fused Multiply-Add: dst[i] = dst[i] + a[i] * b[i]
 */
void simd_vector_fma_f32(
    float* __restrict dst,
    const float* __restrict a,
    const float* __restrict b,
    size_t count
) noexcept;

/**
 * @brief SIMD-accelerated RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * gamma
 */
void simd_rmsnorm_f32(
    const float* __restrict x,
    const float* __restrict gamma,
    float* __restrict y,
    size_t dim,
    float eps = 1e-6f
) noexcept;

} // namespace stv::hal::cpu
