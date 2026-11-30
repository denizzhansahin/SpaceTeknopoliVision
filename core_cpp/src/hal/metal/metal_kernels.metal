// core_cpp/src/hal/metal/metal_kernels.metal
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// 1. Apple Silicon simdgroup_matrix FP16 Matris Çarpım Kerneli
kernel void stv_metal_simdgroup_matmul(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C       [[buffer(2)]],
    constant uint3& dims [[buffer(3)]], // x: M, y: N, z: K
    uint2 threadgroup_pos [[threadgroup_position_in_grid]],
    uint simd_lane_id     [[thread_index_in_simdgroup]])
{
    uint M = dims.x;
    uint N = dims.y;
    uint K = dims.z;

    // 8x8 simdgroup matris parçaları
    simdgroup_matrix<half, 8, 8> acc = simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> a_frag;
    simdgroup_matrix<half, 8, 8> b_frag;

    uint row = threadgroup_pos.y * 8;
    uint col = threadgroup_pos.x * 8;

    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(a_frag, A + row * K + k, K, ulong2(0), false);
        simdgroup_load(b_frag, B + k * N + col, N, ulong2(0), false);
        simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);
    }

    simdgroup_store(acc, C + row * N + col, N, ulong2(0), false);
}

// 2. SwiGLU Aktivasyon Kerneli
kernel void stv_metal_swiglu(
    device const half* input_x [[buffer(0)]],
    device const half* input_g [[buffer(1)]],
    device half* output        [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    half x = input_x[id];
    half g = input_g[id];
    // Swish(x) = x * sigmoid(x)
    half sigmoid_x = 1.0h / (1.0h + exp(-x));
    half swish_x = x * sigmoid_x;
    output[id] = swish_x * g;
}

// 3. Flash-RMSNorm Metal Kerneli
kernel void stv_metal_rmsnorm(
    device const half* input   [[buffer(0)]],
    device const half* gamma   [[buffer(1)]],
    device half* output        [[buffer(2)]],
    constant uint& hidden_dim  [[buffer(3)]],
    constant float& epsilon    [[buffer(4)]],
    uint row_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint t_size [[threads_per_threadgroup]])
{
    device const half* x_row = input + row_id * hidden_dim;
    device half* y_row = output + row_id * hidden_dim;

    threadgroup float sum_sq;
    if (tid == 0) sum_sq = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = tid; i < hidden_dim; i += t_size) {
        float val = float(x_row[i]);
        local_sum += val * val;
    }

    // Atomic or reduction add to sum_sq
    // Simplification for warp/threadgroup
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        sum_sq = rsqrt((local_sum / float(hidden_dim)) + epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sum_sq;
    for (uint i = tid; i < hidden_dim; i += t_size) {
        float val = float(x_row[i]);
        float g = float(gamma[i]);
        y_row[i] = half(val * inv_rms * g);
    }
}
