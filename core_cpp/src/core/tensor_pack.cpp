// core_cpp/src/core/tensor_pack.cpp
#include "stv/core/tensor_pack.hpp"
#include <cstring>
#include <algorithm>

namespace stv::core {

Status TensorPack::nchw_to_nc4hw4_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t H,
    int64_t W
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to nchw_to_nc4hw4_f32");
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return Status::InvalidArgument("Invalid tensor dimensions");
    }

    const int64_t C4 = get_c4(C);
    const int64_t HW = H * W;

    for (int64_t n = 0; n < N; ++n) {
        const float* src_n = src + n * C * HW;
        float* dst_n = dst + n * C4 * HW * 4;

        for (int64_t c4 = 0; c4 < C4; ++c4) {
            float* dst_c4 = dst_n + c4 * HW * 4;
            const int64_t c_base = c4 * 4;

            for (int64_t hw = 0; hw < HW; ++hw) {
                float* dst_pixel = dst_c4 + hw * 4;

                for (int64_t k = 0; k < 4; ++k) {
                    const int64_t c = c_base + k;
                    if (c < C) {
                        dst_pixel[k] = src_n[c * HW + hw];
                    } else {
                        dst_pixel[k] = 0.0f; // Zero-pad missing channels
                    }
                }
            }
        }
    }
    return Status::OK();
}

Status TensorPack::nc4hw4_to_nchw_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t H,
    int64_t W
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to nc4hw4_to_nchw_f32");
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return Status::InvalidArgument("Invalid tensor dimensions");
    }

    const int64_t C4 = get_c4(C);
    const int64_t HW = H * W;

    for (int64_t n = 0; n < N; ++n) {
        const float* src_n = src + n * C4 * HW * 4;
        float* dst_n = dst + n * C * HW;

        for (int64_t c = 0; c < C; ++c) {
            const int64_t c4 = c / 4;
            const int64_t k = c % 4;
            const float* src_c4 = src_n + c4 * HW * 4;
            float* dst_c = dst_n + c * HW;

            for (int64_t hw = 0; hw < HW; ++hw) {
                dst_c[hw] = src_c4[hw * 4 + k];
            }
        }
    }
    return Status::OK();
}

Status TensorPack::nchw_to_nc4hw4_fp16(
    const uint16_t* src,
    uint16_t* dst,
    int64_t N,
    int64_t C,
    int64_t H,
    int64_t W
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to nchw_to_nc4hw4_fp16");
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return Status::InvalidArgument("Invalid tensor dimensions");
    }

    const int64_t C4 = get_c4(C);
    const int64_t HW = H * W;

    for (int64_t n = 0; n < N; ++n) {
        const uint16_t* src_n = src + n * C * HW;
        uint16_t* dst_n = dst + n * C4 * HW * 4;

        for (int64_t c4 = 0; c4 < C4; ++c4) {
            uint16_t* dst_c4 = dst_n + c4 * HW * 4;
            const int64_t c_base = c4 * 4;

            for (int64_t hw = 0; hw < HW; ++hw) {
                uint16_t* dst_pixel = dst_c4 + hw * 4;

                for (int64_t k = 0; k < 4; ++k) {
                    const int64_t c = c_base + k;
                    if (c < C) {
                        dst_pixel[k] = src_n[c * HW + hw];
                    } else {
                        dst_pixel[k] = 0; // FP16 0.0
                    }
                }
            }
        }
    }
    return Status::OK();
}

Status TensorPack::nc4hw4_to_nchw_fp16(
    const uint16_t* src,
    uint16_t* dst,
    int64_t N,
    int64_t C,
    int64_t H,
    int64_t W
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to nc4hw4_to_nchw_fp16");
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return Status::InvalidArgument("Invalid tensor dimensions");
    }

    const int64_t C4 = get_c4(C);
    const int64_t HW = H * W;

    for (int64_t n = 0; n < N; ++n) {
        const uint16_t* src_n = src + n * C4 * HW * 4;
        uint16_t* dst_n = dst + n * C * HW;

        for (int64_t c = 0; c < C; ++c) {
            const int64_t c4 = c / 4;
            const int64_t k = c % 4;
            const uint16_t* src_c4 = src_n + c4 * HW * 4;
            uint16_t* dst_c = dst_n + c * HW;

            for (int64_t hw = 0; hw < HW; ++hw) {
                dst_c[hw] = src_c4[hw * 4 + k];
            }
        }
    }
    return Status::OK();
}

Status TensorPack::nhwc_to_nc4hw4_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t C
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to nhwc_to_nc4hw4_f32");
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return Status::InvalidArgument("Invalid tensor dimensions");
    }

    const int64_t C4 = get_c4(C);
    const int64_t HW = H * W;

    for (int64_t n = 0; n < N; ++n) {
        const float* src_n = src + n * HW * C;
        float* dst_n = dst + n * C4 * HW * 4;

        for (int64_t c4 = 0; c4 < C4; ++c4) {
            float* dst_c4 = dst_n + c4 * HW * 4;
            const int64_t c_base = c4 * 4;

            for (int64_t hw = 0; hw < HW; ++hw) {
                const float* src_pixel = src_n + hw * C;
                float* dst_pixel = dst_c4 + hw * 4;

                for (int64_t k = 0; k < 4; ++k) {
                    const int64_t c = c_base + k;
                    if (c < C) {
                        dst_pixel[k] = src_pixel[c];
                    } else {
                        dst_pixel[k] = 0.0f;
                    }
                }
            }
        }
    }
    return Status::OK();
}

Status TensorPack::nc4hw4_to_nhwc_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t H,
    int64_t W
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to nc4hw4_to_nhwc_f32");
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return Status::InvalidArgument("Invalid tensor dimensions");
    }

    const int64_t C4 = get_c4(C);
    const int64_t HW = H * W;

    for (int64_t n = 0; n < N; ++n) {
        const float* src_n = src + n * C4 * HW * 4;
        float* dst_n = dst + n * HW * C;

        for (int64_t hw = 0; hw < HW; ++hw) {
            float* dst_pixel = dst_n + hw * C;

            for (int64_t c = 0; c < C; ++c) {
                const int64_t c4 = c / 4;
                const int64_t k = c % 4;
                dst_pixel[c] = src_n[(c4 * HW + hw) * 4 + k];
            }
        }
    }
    return Status::OK();
}

Status TensorPack::pad_channels_to_multiple_of_4(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t spatial_size
) {
    if (!src || !dst) return Status::InvalidArgument("Null pointer provided to pad_channels_to_multiple_of_4");
    const int64_t C_padded = round_up_4(C);

    for (int64_t n = 0; n < N; ++n) {
        const float* src_n = src + n * C * spatial_size;
        float* dst_n = dst + n * C_padded * spatial_size;

        std::memcpy(dst_n, src_n, sizeof(float) * C * spatial_size);
        if (C_padded > C) {
            std::memset(dst_n + C * spatial_size, 0, sizeof(float) * (C_padded - C) * spatial_size);
        }
    }
    return Status::OK();
}

} // namespace stv::core
