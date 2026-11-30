// core_cpp/shaders/gles32/conv2d_rgba16f.glsl
#version 320 es
precision highp float;
precision highp image2D;

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// OpenGL ES 3.2 Compute Shader for embedded platforms without Vulkan
// Reads and writes GL_RGBA16F textures via glBindImageTexture & glDispatchCompute
layout(rgba16f, binding = 0) readonly uniform highp image2D u_InImg;
layout(rgba16f, binding = 1) writeonly uniform highp image2D u_OutImg;

layout(location = 2) uniform ivec2 u_Dims; // (width, height)
layout(location = 3) uniform vec4 u_Scale;
layout(location = 4) uniform vec4 u_Bias;

void main() {
    ivec2 coord = ivec2(gl_GlobalInvocationID.xy);
    if (coord.x >= u_Dims.x || coord.y >= u_Dims.y) {
        return;
    }

    vec4 pixel = imageLoad(u_InImg, coord);
    vec4 result = fma(pixel, u_Scale, u_Bias);
    imageStore(u_OutImg, coord, result);
}
