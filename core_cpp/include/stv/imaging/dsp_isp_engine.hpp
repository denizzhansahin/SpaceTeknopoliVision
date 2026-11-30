// core_cpp/include/stv/imaging/dsp_isp_engine.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <vector>
#include <algorithm>

namespace stv::imaging {

/**
 * @brief SpaceTeknopoliVision C++20 SIMD Differential ISP & DSP Processing Engine.
 * 
 * Provides production-grade implementations of:
 * 1. Perona-Malik Anisotropic Partial Differential Equation (PDE) Diffusion.
 * 2. Homomorphic Log-Domain Retinex Illumination Normalization.
 * 3. SIMD Separable Gaussian Illumination Filter.
 * 4. Fused In-Place Dynamic Range Reflectance Restoration.
 */
class DifferentialISPEngine {
public:
    /**
     * @brief 4-Neighborhood Perona-Malik Anisotropic Diffusion PDE Solver.
     * 
     * \frac{\partial I}{\partial t} = \text{div}(c(\|\nabla I\|) \nabla I)
     * For \|\nabla I\| < \kappa : Forward parabolic diffusion (smooths sensor noise).
     * For \|\nabla I\| > \kappa : Backward shock diffusion (sharpens true object edges).
     * 
     * @param src Input single-channel or planar channel float buffer [H * W].
     * @param dst Output float buffer [H * W].
     * @param width Channel width (W).
     * @param height Channel height (H).
     * @param kappa Edge-stopping threshold (default: 0.08f).
     * @param dt Time step (CFL condition requires dt <= 0.20f, default: 0.15f).
     * @param num_steps Number of discrete finite-difference iterations (default: 1).
     */
    static void anisotropic_diffusion_step(
        const float* __restrict src,
        float* __restrict dst,
        size_t width,
        size_t height,
        float kappa = 0.08f,
        float dt = 0.15f,
        int32_t num_steps = 1
    ) noexcept;

    /**
     * @brief High-Speed Separable 1D Gaussian Blur for Real-Time Illumination Estimation.
     * 
     * Convolves input with a 1D symmetric kernel along rows, then along columns:
     * L(x, y) = G_\sigma(x) * (G_\sigma(y) * I(x, y))
     * Complexity is O(2 * H * W * K) instead of O(H * W * K^2).
     * 
     * @param src Input buffer [H * W]
     * @param dst Output buffer [H * W]
     * @param width Image width
     * @param height Image height
     * @param radius Gaussian half-kernel radius (kernel_size = 2*radius + 1)
     * @param sigma Gaussian standard deviation (if <= 0, computed as radius / 3.0f)
     */
    static void fast_separable_gaussian_blur(
        const float* __restrict src,
        float* __restrict dst,
        size_t width,
        size_t height,
        int32_t radius = 3,
        float sigma = -1.0f
    ) noexcept;

    /**
     * @brief Homomorphic Log-Domain Retinex Illumination Normalization.
     * 
     * I(x, y) = L(x, y) * R(x, y)
     * R(x, y) = \ln(I(x, y) + \epsilon) - \ln(L(x, y) + \epsilon)
     * Followed by canonical min-max normalization into [0, 1].
     * 
     * @param img Input image channel [count]
     * @param illumination Estimated illumination field [count]
     * @param out_reflectance Normalized reflectance output [count]
     * @param count Total number of pixels
     * @param eps Numerical stabilizer
     */
    static void homomorphic_retinex_normalize(
        const float* __restrict img,
        const float* __restrict illumination,
        float* __restrict out_reflectance,
        size_t count,
        float eps = 1e-4f
    ) noexcept;

    /**
     * @brief Fused In-Place Retinex Illumination Correction for NCHW Planar Buffers.
     * 
     * For each of the 3 color channels:
     * 1. Computes smooth illumination L = G_sigma * I
     * 2. Extracts log-reflectance R = ln(I+eps) - ln(L+eps)
     * 3. Projects R to [0, 1]
     * 4. Blends output: I_fused = (1 - lambda) * I + lambda * R
     * 
     * @param data_nchw Float pointer to NCHW buffer (channels: 3)
     * @param width Width of active image area
     * @param height Height of active image area
     * @param stride_w Row stride in floats
     * @param lambda Retinex enhancement blend weight (0.0: pass-through, 1.0: pure reflectance, default: 0.35f)
     */
    static void apply_retinex_illumination_correction(
        float* __restrict data_nchw,
        size_t width,
        size_t height,
        size_t stride_w,
        float lambda = 0.35f
    ) noexcept;
};

} // namespace stv::imaging

// C ABI Exports for dynamic / Python linkage
extern "C" {
    void stv_dsp_anisotropic_diffusion(
        const float* src, float* dst, size_t width, size_t height, float kappa, float dt, int32_t num_steps
    );
    void stv_dsp_retinex_normalize(
        const float* img, const float* illumination, float* out_reflectance, size_t count, float eps
    );
    void stv_dsp_separable_blur(
        const float* src, float* dst, size_t width, size_t height, int32_t radius, float sigma
    );
}
