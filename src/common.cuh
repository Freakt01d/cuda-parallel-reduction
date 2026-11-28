// Shared helpers: error checking, device query, L2 flushing and event timing.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", __FILE__, \
                         __LINE__, cudaGetErrorString(err_), #call);              \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

struct DeviceInfo {
    int id = 0;
    std::string name;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    int max_threads_per_sm = 0;
    int l2_bytes = 0;
    size_t total_mem = 0;
    int mem_clock_khz = 0;   // as reported by the driver
    int bus_width_bits = 0;
    double peak_bw_gbs = 0;  // 2 (DDR) * clock * bus width, the usual "theoretical" number
    int runtime_version = 0, driver_version = 0;
};

inline DeviceInfo query_device(int dev = 0) {
    DeviceInfo d;
    d.id = dev;
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.sm_count = p.multiProcessorCount;
    d.max_threads_per_sm = p.maxThreadsPerMultiProcessor;
    d.l2_bytes = p.l2CacheSize;
    d.total_mem = p.totalGlobalMem;
    // Clock fields were removed from cudaDeviceProp in CUDA 13, attributes work on 12 and 13.
    CUDA_CHECK(cudaDeviceGetAttribute(&d.mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&d.bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    d.peak_bw_gbs = 2.0 * d.mem_clock_khz * 1e3 * (d.bus_width_bits / 8.0) / 1e9;
    CUDA_CHECK(cudaRuntimeGetVersion(&d.runtime_version));
    CUDA_CHECK(cudaDriverGetVersion(&d.driver_version));
    return d;
}

// Writing a buffer twice the size of L2 before each timed run evicts the input,
// so every run reads from DRAM instead of hitting a warm cache.
class L2Flusher {
public:
    explicit L2Flusher(size_t l2_bytes) : bytes_(2 * l2_bytes) {
        if (bytes_) CUDA_CHECK(cudaMalloc(&buf_, bytes_));
    }
    ~L2Flusher() {
        if (buf_) cudaFree(buf_);
    }
    L2Flusher(const L2Flusher&) = delete;
    L2Flusher& operator=(const L2Flusher&) = delete;
    void flush(cudaStream_t s) {
        if (buf_) CUDA_CHECK(cudaMemsetAsync(buf_, flip_ ^= 1, bytes_, s));
    }

private:
    void* buf_ = nullptr;
    size_t bytes_ = 0;
    int flip_ = 0;
};

struct Timing {
    double mean_ms = 0, median_ms = 0, min_ms = 0;
    int iters = 0;
};

// Times `fn` with a CUDA event pair around every run (after `warmup` untimed runs).
// The optional L2 flush happens outside the event pair, so it is not counted.
template <typename F>
Timing time_gpu(F&& fn, int warmup, int iters, cudaStream_t stream, L2Flusher* flusher) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<cudaEvent_t> ev(2 * static_cast<size_t>(iters));
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < iters; ++i) {
        if (flusher) flusher->flush(stream);
        CUDA_CHECK(cudaEventRecord(ev[2 * i], stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev[2 * i + 1], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());
    std::vector<double> ms(iters);
    for (int i = 0; i < iters; ++i) {
        float t = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t, ev[2 * i], ev[2 * i + 1]));
        ms[i] = t;
    }
    for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
    Timing r;
    r.iters = iters;
    double sum = 0;
    for (double v : ms) sum += v;
    r.mean_ms = sum / iters;
    std::sort(ms.begin(), ms.end());
    r.median_ms = (iters % 2) ? ms[iters / 2] : 0.5 * (ms[iters / 2 - 1] + ms[iters / 2]);
    r.min_ms = ms.front();
    return r;
}
