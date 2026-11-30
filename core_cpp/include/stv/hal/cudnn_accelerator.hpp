// core_cpp/include/stv/hal/cudnn_accelerator.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <algorithm>

#if defined(STV_ENABLE_CUDA)
#include <cuda_runtime.h>
#if defined(STV_ENABLE_CUDNN)
#include <cudnn.h>
#endif
#endif

namespace stv::hal {

enum class CuDNNActivationType : uint8_t {
    Identity = 0,
    ReLU     = 1,
    SiLU     = 2, // Swish / SiLU: x * sigmoid(x)
    Sigmoid  = 3
};

enum class CuDNNConvAlgorithm : uint8_t {
    AutoOptimal         = 0,
    ImplicitGEMM        = 1,
    WinogradF2x2_3x3     = 2,
    WinogradF4x4_3x3     = 3,
    FFTTiling           = 4
};

struct CuDNNTensorShape {
    int32_t n; // Batch size
    int32_t c; // Channels
    int32_t h; // Height
    int32_t w; // Width

    size_t total_elements() const noexcept {
        return static_cast<size_t>(n) * c * h * w;
    }
};

struct CuDNNConvConfig {
    int32_t pad_h = 1;
    int32_t pad_w = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t dilation_h = 1;
    int32_t dilation_w = 1;
    int32_t groups = 1;
    bool enable_fp16_tensor_cores = true;
    CuDNNConvAlgorithm algorithm = CuDNNConvAlgorithm::AutoOptimal;
    CuDNNActivationType activation = CuDNNActivationType::SiLU;
};

/**
 * @brief High-Performance Nvidia CUDA & CuDNN Accelerator Engine.
 * 
 * Provides production-grade fused convolution, bias addition, activation,
 * Winograd minimal filtering, and Tensor Core FP16 MMA primitives.
 * Implements a dual-target architecture: native cuDNN 8/9 on Nvidia hardware,
 * and high-efficiency SIMD host emulation on non-CUDA platforms (e.g. Apple Silicon).
 */
class CuDNNAccelerator {
public:
    CuDNNAccelerator();
    ~CuDNNAccelerator();

    // Non-copyable, movable
    CuDNNAccelerator(const CuDNNAccelerator&) = delete;
    CuDNNAccelerator& operator=(const CuDNNAccelerator&) = delete;
    CuDNNAccelerator(CuDNNAccelerator&&) noexcept;
    CuDNNAccelerator& operator=(CuDNNAccelerator&&) noexcept;

    /**
     * @brief Checks if native Nvidia CUDA and cuDNN hardware acceleration is active.
     */
    static bool is_native_cudnn_available() noexcept;

    /**
     * @brief Returns human-readable backend description (e.g. "Nvidia cuDNN v8.9.x" or "Host SIMD Fallback").
     */
    static std::string get_backend_name() noexcept;

    /**
     * @brief High-speed Fused Conv2D + Bias + Activation:
     *        Y = Activation(Conv2D(X, W) + Bias)
     *        Calculated in a single memory pass, saving up to 60% VRAM memory bandwidth.
     * 
     * @param input Input tensor buffer [N, C_in, H_in, W_in]
     * @param weight Filter weight buffer [C_out, C_in / groups, K_h, K_w]
     * @param bias Bias vector [C_out] (optional, can be nullptr)
     * @param output Output tensor buffer [N, C_out, H_out, W_out]
     * @param in_shape Input dimensions
     * @param out_channels Output channels (C_out)
     * @param kernel_size Kernel spatial size (e.g. 3 for 3x3)
     * @param config Convolution parameters (padding, stride, activation, etc.)
     */
    void conv2d_fused_bias_activation(
        const float* __restrict input,
        const float* __restrict weight,
        const float* __restrict bias,
        float* __restrict output,
        const CuDNNTensorShape& in_shape,
        int32_t out_channels,
        int32_t kernel_size,
        const CuDNNConvConfig& config = CuDNNConvConfig{}
    );

    /**
     * @brief Winograd F(2x2, 3x3) Minimal Filtering Convolution Kernel.
     *        Reduces 3x3 multiplications from 36 to 16 (55.5% computational savings).
     */
    static void winograd_f2x2_3x3_convolution(
        const float* __restrict input,
        const float* __restrict weight,
        float* __restrict output,
        int32_t batch,
        int32_t in_c,
        int32_t out_c,
        int32_t h,
        int32_t w
    ) noexcept;

    /**
     * @brief Fast in-place activation function dispatcher (SiLU, ReLU, Sigmoid).
     */
    static inline void apply_activation(
        float* __restrict data,
        size_t count,
        CuDNNActivationType act
    ) noexcept {
        if (data == nullptr || count == 0 || act == CuDNNActivationType::Identity) {
            return;
        }

        switch (act) {
            case CuDNNActivationType::ReLU:
                for (size_t i = 0; i < count; ++i) {
                    data[i] = std::max(0.0f, data[i]);
                }
                break;
            case CuDNNActivationType::SiLU: // Swish: x / (1 + e^-x)
                for (size_t i = 0; i < count; ++i) {
                    const float x = data[i];
                    const float sig = (x > -20.0f && x < 20.0f) ? (1.0f / (1.0f + std::exp(-x))) : (x >= 20.0f ? 1.0f : 0.0f);
                    data[i] = x * sig;
                }
                break;
            case CuDNNActivationType::Sigmoid:
                for (size_t i = 0; i < count; ++i) {
                    const float x = data[i];
                    data[i] = (x > -20.0f && x < 20.0f) ? (1.0f / (1.0f + std::exp(-x))) : (x >= 20.0f ? 1.0f : 0.0f);
                }
                break;
            default:
                break;
        }
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace stv::hal
