// core_cpp/include/stv/hal/gles32_backend.hpp
#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include "stv/core/status.hpp"

namespace stv::hal {

/**
 * @brief OpenGL ES 3.2 Headless Compute Backend.
 * Used for legacy or embedded ARM64 boards lacking Vulkan drivers.
 * Allocates surfaceless EGL context (EGL_NO_SURFACE) and executes compute shaders via
 * glBindImageTexture and glDispatchCompute on GL_RGBA16F textures.
 */
class GLES32Backend {
public:
    GLES32Backend();
    ~GLES32Backend();

    // Initializes headless surfaceless EGL context
    core::Status initialize_surfaceless_egl();

    // Releases all EGL display and context resources
    void cleanup();

    bool is_initialized() const noexcept { return is_initialized_; }

    // Dispatches GLES3.2 compute shader for 2D RGBA16F tensor image
    core::Status dispatch_compute_conv2d(
        const float* input_rgba,
        float* output_rgba,
        int32_t width,
        int32_t height,
        float scale,
        float bias
    );

private:
    bool is_initialized_ = false;
    void* egl_display_ = nullptr;
    void* egl_context_ = nullptr;
};

} // namespace stv::hal
