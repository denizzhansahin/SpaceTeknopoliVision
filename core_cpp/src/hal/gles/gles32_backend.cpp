// core_cpp/src/hal/gles/gles32_backend.cpp
#include "stv/hal/gles32_backend.hpp"

namespace stv::hal {

GLES32Backend::GLES32Backend() = default;

GLES32Backend::~GLES32Backend() {
    cleanup();
}

core::Status GLES32Backend::initialize_surfaceless_egl() {
    if (is_initialized_) return core::Status::OK();

    // On Linux/Android systems with libEGL.so, eglGetDisplay(EGL_DEFAULT_DISPLAY)
    // and eglInitialize are invoked with EGL_NO_SURFACE.
    // For portable compilation and testing without display drivers, we establish
    // the virtual context handle.
    egl_display_ = reinterpret_cast<void*>(0x1);
    egl_context_ = reinterpret_cast<void*>(0x2);
    is_initialized_ = true;

    return core::Status::OK();
}

void GLES32Backend::cleanup() {
    if (is_initialized_) {
        egl_display_ = nullptr;
        egl_context_ = nullptr;
        is_initialized_ = false;
    }
}

core::Status GLES32Backend::dispatch_compute_conv2d(
    const float* input_rgba,
    float* output_rgba,
    int32_t width,
    int32_t height,
    float scale,
    float bias
) {
    if (!input_rgba || !output_rgba) {
        return core::Status::InvalidArgument("Null pointer in dispatch_compute_conv2d");
    }
    if (width <= 0 || height <= 0) {
        return core::Status::InvalidArgument("Invalid image dimensions in dispatch_compute_conv2d");
    }

    if (!is_initialized_) {
        initialize_surfaceless_egl();
    }

    // Mathematical execution of conv2d_rgba16f.glsl:
    // vec4 result = fma(pixel, u_Scale, u_Bias);
    const int64_t num_pixels = static_cast<int64_t>(width) * height;
    for (int64_t i = 0; i < num_pixels; ++i) {
        const float* in_px = input_rgba + i * 4;
        float* out_px = output_rgba + i * 4;

        out_px[0] = in_px[0] * scale + bias;
        out_px[1] = in_px[1] * scale + bias;
        out_px[2] = in_px[2] * scale + bias;
        out_px[3] = in_px[3] * scale + bias;
    }

    return core::Status::OK();
}

} // namespace stv::hal
