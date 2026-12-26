#include <cuda_runtime.h>
#include <float.h>

__device__ __forceinline__ float atomicMinFloat(float* addr, float value) {
    int* addr_as_i = (int*)addr;
    int old = *addr_as_i, assumed;

    do {
        assumed = old;
        //If current stored value is already <= value, stop early
        if (__int_as_float(assumed) <= value) break;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(value));
    } while (assumed != old);

    return __int_as_float(old);
}

__device__ __forceinline__ float warpReduceMin(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fminf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__global__ void init_result(float* result) {
    result[0] = FLT_MAX;
}

__global__ void min_kernel(const float* input, float* result, int N) {
    __shared__ float shared[32]; //Max 32 warps per block (256 threads = 8 warps)

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    //Load element (out-of-bounds threads get FLT_MAX identity)
    float val = (idx < N) ? input[idx] : FLT_MAX;

    //Reduce within each warp
    val = warpReduceMin(val);

    //Store each warp's minimum into shared memory
    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    //First warp reduces the per-warp minimums
    if (warp_id == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        val = (lane < num_warps) ? shared[lane] : FLT_MAX;
        val = warpReduceMin(val);

        //Thread 0 atomically updates the global result
        if (lane == 0) {
            atomicMinFloat(result, val);
        }
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    init_result<<<1, 1>>>(result);
    min_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
