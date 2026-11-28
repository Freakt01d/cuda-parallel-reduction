// Sum reduction kernels, one optimization per version.
//
// Every kernel reduces `n` input values to one partial sum per block and writes it
// to out[blockIdx.x]. The host driver (reduce.cuh) launches the same kernel again
// on the partials until a single value is left.
//
// All kernels are templated on the input type (float, int, __half) and on the
// accumulator type. half inputs are summed in float.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

// ---------------------------------------------------------------------------------
// Type helpers
// ---------------------------------------------------------------------------------
template <typename T> struct AccumOf { using type = T; };
template <> struct AccumOf<__half> { using type = float; };
template <typename T> using accum_t = typename AccumOf<T>::type;

template <typename AccT, typename T>
__device__ __forceinline__ AccT to_accum(T v) { return static_cast<AccT>(v); }
template <>
__device__ __forceinline__ float to_accum<float, __half>(__half v) { return __half2float(v); }

// 16-byte vector loads: 4 floats, 4 ints or 8 halves per load instruction.
template <typename T> struct VecLoad;
template <> struct VecLoad<float> {
    using vec = float4;
    static constexpr int width = 4;
    __device__ __forceinline__ static float sum(const float4& v) { return (v.x + v.y) + (v.z + v.w); }
};
template <> struct VecLoad<int> {
    using vec = int4;
    static constexpr int width = 4;
    __device__ __forceinline__ static int sum(const int4& v) { return (v.x + v.y) + (v.z + v.w); }
};
template <> struct VecLoad<__half> {
    using vec = uint4;  // 8 packed halves
    static constexpr int width = 8;
    // Unpack with bit intrinsics. Casting &v to a __half2 pointer instead makes
    // nvcc split the 128-bit load into four 32-bit loads (checked in the SASS).
    __device__ __forceinline__ static float pair(unsigned u) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(u & 0xFFFFu))) +
               __half2float(__ushort_as_half(static_cast<unsigned short>(u >> 16)));
    }
    __device__ __forceinline__ static float sum(const uint4& v) {
        return (pair(v.x) + pair(v.y)) + (pair(v.z) + pair(v.w));
    }
};

// ---------------------------------------------------------------------------------
// Block-level helpers
// ---------------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

// Tree in shared memory down to 64 values, then the first warp finishes with
// shuffles. No __syncthreads() is needed for the last 32 values because a warp's
// shuffle is already synchronized. The result is valid in thread 0.
template <int BLOCK, typename AccT>
__device__ __forceinline__ AccT block_reduce_smem_then_shfl(AccT* s, unsigned tid) {
    static_assert(BLOCK >= 64 && (BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two >= 64");
#pragma unroll
    for (unsigned stride = BLOCK / 2; stride > 32; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    AccT v = AccT(0);
    if (tid < 32) {
        v = s[tid] + s[tid + 32];
        v = warp_reduce_sum(v);
    }
    return v;
}

// ---------------------------------------------------------------------------------
// v0: interleaved addressing with a divergent branch.
// Each thread loads one element. At every step only threads whose id is a multiple
// of 2*stride do work, so active and idle threads are mixed inside every warp, and
// the % is an integer division.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v0_interleaved_divergent(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + tid;
    s[tid] = (i < n) ? to_accum<AccT>(in[i]) : AccT(0);
    __syncthreads();

    for (unsigned stride = 1; stride < BLOCK; stride *= 2) {
        if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// ---------------------------------------------------------------------------------
// v1: interleaved addressing, strided index.
// Same tree, but the active threads are now contiguous (thread t works on index
// 2*stride*t), so whole warps either work or skip. The cost moves elsewhere: the
// strided shared memory index makes threads of a warp hit the same bank.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v1_interleaved_strided(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + tid;
    s[tid] = (i < n) ? to_accum<AccT>(in[i]) : AccT(0);
    __syncthreads();

    for (unsigned stride = 1; stride < BLOCK; stride *= 2) {
        const unsigned idx = 2 * stride * tid;
        if (idx < BLOCK) s[idx] += s[idx + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// ---------------------------------------------------------------------------------
// v2: sequential addressing.
// Thread t adds s[t + stride] into s[t] with the stride halving each step. Active
// threads are contiguous (no divergence inside full warps) and consecutive threads
// touch consecutive words (no bank conflicts).
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v2_sequential(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + tid;
    s[tid] = (i < n) ? to_accum<AccT>(in[i]) : AccT(0);
    __syncthreads();

    for (unsigned stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// ---------------------------------------------------------------------------------
// v3: first add during load.
// In v2 half the threads are idle from the first step. Here each thread loads two
// elements (BLOCK apart, so both loads stay coalesced) and adds them before the
// tree starts. Each block covers 2*BLOCK elements, so half as many blocks.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v3_first_add(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * (2 * BLOCK) + tid;
    AccT v = AccT(0);
    if (i < n) v = to_accum<AccT>(in[i]);
    if (i + BLOCK < n) v += to_accum<AccT>(in[i + BLOCK]);
    s[tid] = v;
    __syncthreads();

    for (unsigned stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// ---------------------------------------------------------------------------------
// v4: warp shuffles for the last 32 values.
// Same as v3 until 64 values are left. Then one warp finishes with
// __shfl_down_sync: no shared memory traffic and no block-wide barriers for the
// last 6 steps, which in v3 were barriers with only a few threads doing work.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v4_warp_shuffle(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * (2 * BLOCK) + tid;
    AccT v = AccT(0);
    if (i < n) v = to_accum<AccT>(in[i]);
    if (i + BLOCK < n) v += to_accum<AccT>(in[i + BLOCK]);
    s[tid] = v;
    __syncthreads();

    const AccT r = block_reduce_smem_then_shfl<BLOCK>(s, tid);
    if (tid == 0) out[blockIdx.x] = r;
}

// ---------------------------------------------------------------------------------
// v5: grid-stride loop, many elements per thread.
// The grid is sized to fill the GPU once (SMs x resident blocks per SM) instead of
// one block per 512 elements. Each thread keeps a running sum in a register while
// striding through the input, so the shared memory tree runs once per block
// instead of once per 512 elements, and the partial-sum pass gets tiny.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v5_grid_stride(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * BLOCK;
    AccT v = AccT(0);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + tid; i < n; i += stride) v += to_accum<AccT>(in[i]);
    s[tid] = v;
    __syncthreads();

    const AccT r = block_reduce_smem_then_shfl<BLOCK>(s, tid);
    if (tid == 0) out[blockIdx.x] = r;
}

// ---------------------------------------------------------------------------------
// v6: 16-byte vectorized loads (float4 for float).
// Same loop as v5, but every load instruction fetches 16 bytes. A quarter of the
// load instructions (an eighth for half) for the same bytes, and more bytes in
// flight per thread. Leftover elements (n not a multiple of the vector width) are
// picked up by a scalar tail loop.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v6_vectorized(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    using V = VecLoad<InT>;
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * BLOCK;
    const size_t gtid = static_cast<size_t>(blockIdx.x) * BLOCK + tid;
    const size_t n_vec = n / V::width;
    const typename V::vec* in_vec = reinterpret_cast<const typename V::vec*>(in);  // cudaMalloc gives 256B alignment

    AccT v = AccT(0);
    for (size_t i = gtid; i < n_vec; i += stride) v += V::sum(in_vec[i]);
    for (size_t i = n_vec * V::width + gtid; i < n; i += stride) v += to_accum<AccT>(in[i]);
    s[tid] = v;
    __syncthreads();

    const AccT r = block_reduce_smem_then_shfl<BLOCK>(s, tid);
    if (tid == 0) out[blockIdx.x] = r;
}

// ---------------------------------------------------------------------------------
// v7: four independent vector loads per loop iteration.
// v6 issues one load, waits for it, adds, and loops. Here each thread issues four
// 16-byte loads back to back (each still coalesced across the warp) into separate
// accumulators, so four requests are in flight per thread before the first add.
// This is roughly the tile shape CUB uses for its reduction.
// ---------------------------------------------------------------------------------
template <int BLOCK, typename InT, typename AccT>
__global__ void __launch_bounds__(BLOCK)
reduce_v7_vectorized_unroll4(const InT* __restrict__ in, AccT* __restrict__ out, size_t n) {
    using V = VecLoad<InT>;
    __shared__ AccT s[BLOCK];
    const unsigned tid = threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * BLOCK;
    const size_t gtid = static_cast<size_t>(blockIdx.x) * BLOCK + tid;
    const size_t n_vec = n / V::width;
    const typename V::vec* in_vec = reinterpret_cast<const typename V::vec*>(in);

    AccT a0 = AccT(0), a1 = AccT(0), a2 = AccT(0), a3 = AccT(0);
    size_t i = gtid;
    for (; i + 3 * stride < n_vec; i += 4 * stride) {
        const typename V::vec x0 = in_vec[i];
        const typename V::vec x1 = in_vec[i + stride];
        const typename V::vec x2 = in_vec[i + 2 * stride];
        const typename V::vec x3 = in_vec[i + 3 * stride];
        a0 += V::sum(x0);
        a1 += V::sum(x1);
        a2 += V::sum(x2);
        a3 += V::sum(x3);
    }
    for (; i < n_vec; i += stride) a0 += V::sum(in_vec[i]);
    for (size_t j = n_vec * V::width + gtid; j < n; j += stride) a1 += to_accum<AccT>(in[j]);
    s[tid] = (a0 + a1) + (a2 + a3);
    __syncthreads();

    const AccT r = block_reduce_smem_then_shfl<BLOCK>(s, tid);
    if (tid == 0) out[blockIdx.x] = r;
}
