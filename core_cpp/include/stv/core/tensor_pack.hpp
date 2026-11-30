// core_cpp/include/stv/core/tensor_pack.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <algorithm>
#include <cmath>
#include "stv/core/status.hpp"

namespace stv::core {

/**
 * @brief Memory layout converter for mobile GPU inference.
 * Mobile GPUs (Qualcomm Adreno & ARM Mali) process 4-channel vector types (RGBA, half4, f16vec4)
 * with peak memory bandwidth. TensorPack maps between standard NCHW, NHWC and NC4HW4 layouts.
 * 
 * NC4HW4: [N, ceil(C/4), H, W, 4]
 * All buffers are guaranteed to be 64-byte cache-line aligned.
 */
class TensorPack {
public:
    // Helper to compute padded channel count
    static inline int64_t round_up_4(int64_t c) noexcept {
        return (c + 3) & ~3;
    }

    static inline int64_t get_c4(int64_t c) noexcept {
        return (c + 3) / 4;
    }

    // 1. FP32 NCHW <-> NC4HW4 Conversions
    static Status nchw_to_nc4hw4_f32(
        const float* src,
        float* dst,
        int64_t N,
        int64_t C,
        int64_t H,
        int64_t W
    );

    static Status nc4hw4_to_nchw_f32(
        const float* src,
        float* dst,
        int64_t N,
        int64_t C,
        int64_t H,
        int64_t W
    );

    // 2. FP16 (uint16_t bit pattern) NCHW <-> NC4HW4 Conversions
    static Status nchw_to_nc4hw4_fp16(
        const uint16_t* src,
        uint16_t* dst,
        int64_t N,
        int64_t C,
        int64_t H,
        int64_t W
    );

    static Status nc4hw4_to_nchw_fp16(
        const uint16_t* src,
        uint16_t* dst,
        int64_t N,
        int64_t C,
        int64_t H,
        int64_t W
    );

    // 3. NHWC (e.g. standard camera image [H, W, C]) <-> NC4HW4 Conversions
    static Status nhwc_to_nc4hw4_f32(
        const float* src,
        float* dst,
        int64_t N,
        int64_t H,
        int64_t W,
        int64_t C
    );

    static Status nc4hw4_to_nhwc_f32(
        const float* src,
        float* dst,
        int64_t N,
        int64_t C,
        int64_t H,
        int64_t W
    );

    // 4. In-place padding utility for channel dimension
    static Status pad_channels_to_multiple_of_4(
        const float* src,
        float* dst,
        int64_t N,
        int64_t C,
        int64_t spatial_size
    );
};

} // namespace stv::core
