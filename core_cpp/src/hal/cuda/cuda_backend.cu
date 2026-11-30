// core_cpp/src/hal/cuda/cuda_backend.cu
#if defined(STV_ENABLE_CUDA)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda::wmma;

namespace stv::hal::cuda {

// 1. RMSNorm CUDA Kernel (Flash-RMSNorm with Warp Shuffle)
__global__ void rms_norm_kernel(
    const half* __restrict__ input,
    const half* __restrict__ gamma,
    half* __restrict__ output,
    int num_tokens,
    int hidden_dim,
    float epsilon) 
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (bid >= num_tokens) return;

    const half* row_in = input + bid * hidden_dim;
    half* row_out = output + bid * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(row_in[i]);
        sum_sq += val * val;
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_variance;
    if (tid == 0) {
        s_variance = rsqrtf((sum_sq / static_cast<float>(hidden_dim)) + epsilon);
    }
    __syncthreads();

    float inv_rms = s_variance;

    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(row_in[i]);
        float g = __half2float(gamma[i]);
        row_out[i] = __float2half(val * inv_rms * g);
    }
}

// 2. WMMA Tensor Core 16x16x16 Matris Çarpımı Kernel
__global__ void wmma_matmul_fp16_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    half* __restrict__ C,
    int M, int N, int K) 
{
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, half> c_frag;

    fill_fragment(c_frag, __float2half(0.0f));

    for (int i = 0; i < K; i += 16) {
        int aRow = warpM * 16;
        int aCol = i;
        int bRow = i;
        int bCol = warpN * 16;

        if (aRow < M && aCol < K && bRow < K && bCol < N) {
            load_matrix_sync(a_frag, A + aRow * K + aCol, K);
            load_matrix_sync(b_frag, B + bCol * K + bRow, K);
            mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    int cRow = warpM * 16;
    int cCol = warpN * 16;
    if (cRow < M && cCol < N) {
        store_matrix_sync(C + cRow * N + cCol, c_frag, N, mem_row_major);
    }
}

} // namespace stv::hal::cuda
#endif
