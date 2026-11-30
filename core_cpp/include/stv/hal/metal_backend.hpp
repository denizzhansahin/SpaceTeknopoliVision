// core_cpp/include/stv/hal/metal_backend.hpp
#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>

namespace stv::hal {

/**
 * @brief Apple Silicon Metal 3 / Unified Memory Manager.
 */
class MetalBackend {
public:
    static bool is_metal_available() noexcept {
#if defined(__APPLE__)
        return true;
#else
        return false;
#endif
    }

    static const char* get_metal_shader_source() noexcept {
        return R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void stv_metal_swiglu(
    device const half* input_x [[buffer(0)]],
    device const half* input_g [[buffer(1)]],
    device half* output        [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    half x = input_x[id];
    half g = input_g[id];
    half sigmoid_x = 1.0h / (1.0h + exp(-x));
    output[id] = (x * sigmoid_x) * g;
}
)";
    }
};

} // namespace stv::hal
