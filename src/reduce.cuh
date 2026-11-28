// Host-side driver: picks the grid for each version and runs passes until one
// value is left. Kept separate from main.cu so the same launch logic is used by
// the benchmark and the tests.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

#include "reduce_kernels.cuh"

constexpr int kBlock = 256;
constexpr int kNumVersions = 8;

struct VersionInfo {
    const char* id;
    const char* name;
};

inline const VersionInfo kVersions[kNumVersions] = {
    {"v0", "interleaved, divergent"},
    {"v1", "interleaved, strided index"},
    {"v2", "sequential addressing"},
    {"v3", "first add during load"},
    {"v4", "warp shuffle tail"},
    {"v5", "grid-stride loop"},
    {"v6", "vectorized 16B loads"},
    {"v7", "vectorized, 4 loads in flight"},
};

// Number of blocks for one pass over `count` elements of type InT.
// v0-v4 use one block per BLOCK (or 2*BLOCK) elements. v5-v7 are grid-stride
// kernels and get at most `max_grid` blocks (one full wave of resident blocks).
template <typename InT>
inline int grid_for(int version, size_t count, int max_grid) {
    const size_t width = static_cast<size_t>(VecLoad<InT>::width);
    size_t per_block = kBlock;
    switch (version) {
        case 3:
        case 4: per_block = 2 * kBlock; break;
        case 6: per_block = kBlock * width; break;
        case 7: per_block = kBlock * width * 4; break;
        default: break;
    }
    size_t g = (count + per_block - 1) / per_block;
    if (version >= 5) g = std::min(g, static_cast<size_t>(max_grid));
    return static_cast<int>(std::max<size_t>(g, 1));
}

template <typename InT, typename AccT>
inline void launch_pass(int version, const InT* in, AccT* out, size_t n, int grid, cudaStream_t stream) {
    switch (version) {
        case 0:
            reduce_v0_interleaved_divergent<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        case 1:
            reduce_v1_interleaved_strided<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        case 2:
            reduce_v2_sequential<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        case 3:
            reduce_v3_first_add<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        case 4:
            reduce_v4_warp_shuffle<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        case 5:
            reduce_v5_grid_stride<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        case 6:
            reduce_v6_vectorized<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
        default:
            reduce_v7_vectorized_unroll4<kBlock, InT, AccT><<<grid, kBlock, 0, stream>>>(in, out, n);
            break;
    }
}

// Scratch space needed for the partial sums of an n-element reduction (per buffer).
inline size_t partials_capacity(size_t n) { return (n + kBlock - 1) / kBlock + 1; }

// Full device-side reduction. Pass 1 reads the input, later passes reduce the
// per-block partial sums with the same kernel, ping-ponging between buf_a and
// buf_b. Returns the device address holding the final sum. No host sync.
template <typename InT>
accum_t<InT>* reduce_sum(int version, const InT* d_in, size_t n, accum_t<InT>* buf_a, accum_t<InT>* buf_b,
                         int max_grid, cudaStream_t stream) {
    using AccT = accum_t<InT>;
    int grid = grid_for<InT>(version, n, max_grid);
    launch_pass<InT, AccT>(version, d_in, buf_a, n, grid, stream);
    size_t count = static_cast<size_t>(grid);
    AccT* src = buf_a;
    AccT* dst = buf_b;
    while (count > 1) {
        grid = grid_for<AccT>(version, count, max_grid);
        launch_pass<AccT, AccT>(version, src, dst, count, grid, stream);
        count = static_cast<size_t>(grid);
        std::swap(src, dst);
    }
    return src;
}
