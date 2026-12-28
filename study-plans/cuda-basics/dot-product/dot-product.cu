#include <cuda_runtime.h>

__inline__ __device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void dot_kernel(const float* A, const float* B, float* result, int N) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float sum=0.0f;
    for (int i = idx; i < N; i += stride) {
        sum = fmaf(A[i], B[i], sum ); 
    }

    sum = warpReduceSum(sum);


    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;

    if (lane == 0) {
        warpSums[warpId] = sum;
    }
    __syncthreads();

    if (warpId == 0) {
        int numWarps = (blockDim.x + warpSize - 1) / warpSize;
        sum = (lane < numWarps) ? warpSums[lane] : 0.0f;
        sum = warpReduceSum(sum);

        if (lane == 0) {
            atomicAdd(result, sum);
        }
    }
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    dot_kernel<<<blocks, threads>>>(A, B, result, N);
    cudaDeviceSynchronize();
}
