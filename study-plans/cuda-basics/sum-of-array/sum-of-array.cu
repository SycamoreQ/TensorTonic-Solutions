#include <cuda_runtime.h>
#include <cstdio>

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void sum_kernel(const float* __restrict__ input, float* __restrict__ output, int n) {
    __shared__ float warpSums[32]; // Max 32 warps per block (1024 threads)

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    //Grid-stride loop: accumulate thread-local sum in registers
    float sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        sum += input[i];
    }

    //Warp-level reduction
    sum = warpReduceSum(sum);

    int lane = tid % warpSize;
    int warpId = tid / warpSize;

    if (lane == 0) {
        warpSums[warpId] = sum;
    }
    __syncthreads();

    //First warp reduces all warp sums in the block
    int numWarps = (blockDim.x + warpSize - 1) / warpSize;
    sum = (tid < numWarps) ? warpSums[lane] : 0.0f;

    if (warpId == 0) {
        sum = warpReduceSum(sum);
    }

    //Add block total to global output
    if (tid == 0) {
        atomicAdd(output, sum);
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
