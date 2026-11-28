// reduce_bench: benchmark and correctness tests for the reduction kernels.
//
//   reduce_bench                      float, sizes 1M..256M, all versions + CUB + copy
//   reduce_bench --dtype half         same for half (summed in float) or int
//   reduce_bench --test               correctness sweep over odd sizes, all types
//   reduce_bench --profile ...        one run per kernel, for Nsight Compute
//
// Run with --help for all options.
#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_fp16.h>

#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "common.cuh"
#include "reduce.cuh"

namespace {

// ---------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------
struct Options {
    std::string dtype = "float";
    std::vector<size_t> sizes = {size_t(1) << 20, size_t(4) << 20, size_t(16) << 20, size_t(64) << 20,
                                 size_t(256) << 20};
    std::vector<int> versions = {0, 1, 2, 3, 4, 5, 6, 7};
    int warmup = 10;
    int iters = 100;
    bool flush = true;
    bool cub = true;
    bool copy = true;
    bool check = true;
    bool test = false;
    bool profile = false;
    std::string csv;  // default: results/reduce_<dtype>.csv
    double peak_override = 0;
};

void print_usage() {
    std::printf(
        "Usage: reduce_bench [options]\n"
        "  --dtype float|int|half   element type (default float; half is summed in float)\n"
        "  --sizes 1M,4M,...        element counts, K/M/G suffixes allowed (default 1M,4M,16M,64M,256M)\n"
        "  --versions 0,3,7|all|none  kernel versions to run (default all)\n"
        "  --iters N                timed runs per kernel (default 100)\n"
        "  --warmup N               untimed runs before timing (default 10)\n"
        "  --no-flush               keep L2 warm between runs (default: flush before every run)\n"
        "  --no-cub                 skip cub::DeviceReduce::Sum\n"
        "  --no-copy                skip the copy-kernel bandwidth baseline\n"
        "  --peak-gbs X             override the peak DRAM bandwidth used for %% of peak\n"
        "  --csv PATH               results file (default results/reduce_<dtype>.csv)\n"
        "  --test                   correctness sweep: odd sizes, every version, every dtype\n"
        "  --profile                one untimed run per kernel and size (use under ncu)\n");
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) out.push_back(item);
    return out;
}

size_t parse_count(const std::string& s) {
    size_t mult = 1;
    std::string num = s;
    const char last = static_cast<char>(std::toupper(static_cast<unsigned char>(s.back())));
    if (last == 'K') mult = size_t(1) << 10;
    if (last == 'M') mult = size_t(1) << 20;
    if (last == 'G') mult = size_t(1) << 30;
    if (mult != 1) num = s.substr(0, s.size() - 1);
    return static_cast<size_t>(std::stoull(num)) * mult;
}

Options parse_args(int argc, char** argv) {
    Options o;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            std::exit(EXIT_FAILURE);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage();
            std::exit(0);
        } else if (a == "--dtype") {
            o.dtype = need(i);
        } else if (a == "--sizes") {
            o.sizes.clear();
            for (const auto& s : split(need(i), ',')) o.sizes.push_back(parse_count(s));
        } else if (a == "--versions") {
            const std::string v = need(i);
            o.versions.clear();
            if (v == "all") o.versions = {0, 1, 2, 3, 4, 5, 6, 7};
            if (v != "all" && v != "none")
                for (const auto& s : split(v, ',')) o.versions.push_back(std::stoi(s[0] == 'v' ? s.substr(1) : s));
        } else if (a == "--iters") {
            o.iters = std::max(1, std::stoi(need(i)));
        } else if (a == "--warmup") {
            o.warmup = std::max(0, std::stoi(need(i)));
        } else if (a == "--no-flush") {
            o.flush = false;
        } else if (a == "--no-cub") {
            o.cub = false;
        } else if (a == "--no-copy") {
            o.copy = false;
        } else if (a == "--peak-gbs") {
            o.peak_override = std::stod(need(i));
        } else if (a == "--csv") {
            o.csv = need(i);
        } else if (a == "--test") {
            o.test = true;
        } else if (a == "--profile") {
            o.profile = true;
        } else {
            std::fprintf(stderr, "unknown option %s\n\n", a.c_str());
            print_usage();
            std::exit(EXIT_FAILURE);
        }
    }
    for (int v : o.versions)
        if (v < 0 || v >= kNumVersions) {
            std::fprintf(stderr, "version %d does not exist (0..%d)\n", v, kNumVersions - 1);
            std::exit(EXIT_FAILURE);
        }
    if (o.dtype != "float" && o.dtype != "int" && o.dtype != "half") {
        std::fprintf(stderr, "--dtype must be float, int or half\n");
        std::exit(EXIT_FAILURE);
    }
    if (o.profile) {
        o.warmup = 0;
        o.iters = 1;
        o.flush = false;
        o.copy = false;
        o.check = false;
    }
    if (o.csv.empty()) o.csv = "results/reduce_" + o.dtype + ".csv";
    return o;
}

// ---------------------------------------------------------------------------------
// Input data. Values are deterministic, so every run and every machine sums the
// same numbers. float/half values are in [0, 1); int values are in [0, 8), small
// enough that 256M of them still fit in an int32 sum.
// ---------------------------------------------------------------------------------
uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
template <typename T> T make_value(uint64_t i);
template <> float make_value<float>(uint64_t i) { return static_cast<float>(splitmix64(i) >> 40) * (1.0f / 16777216.0f); }
template <> int make_value<int>(uint64_t i) { return static_cast<int>(splitmix64(i) >> 61); }
template <> __half make_value<__half>(uint64_t i) { return __float2half(make_value<float>(i)); }

template <typename T> double to_double(T v) { return static_cast<double>(v); }
template <> double to_double<__half>(__half v) { return static_cast<double>(__half2float(v)); }

template <typename T> const char* type_name();
template <> const char* type_name<float>() { return "float"; }
template <> const char* type_name<int>() { return "int"; }
template <> const char* type_name<__half>() { return "half"; }

// Floating-point sums depend on the order of the additions, so float and half are
// compared with a relative tolerance (all inputs are positive, so the reference is
// also the sum of magnitudes). Integer sums must match exactly.
template <typename T>
bool result_ok(double got, double ref, double* rel_err) {
    *rel_err = ref != 0 ? std::fabs(got - ref) / std::fabs(ref) : std::fabs(got);
    if constexpr (std::is_same_v<T, int>) return got == ref;
    return *rel_err <= 1e-5;
}

// ---------------------------------------------------------------------------------
// Baselines
// ---------------------------------------------------------------------------------
struct HalfToFloat {
    __host__ __device__ float operator()(const __half& h) const { return __half2float(h); }
};

// cub::DeviceReduce::Sum with its temporary storage. half input goes through a
// transform iterator so CUB accumulates in float, like our kernels.
template <typename T>
class CubSum {
public:
    using AccT = accum_t<T>;
    CubSum(const T* d_in, AccT* d_out, cudaStream_t stream) : in_(d_in), out_(d_out), stream_(stream) {}
    ~CubSum() {
        if (temp_) cudaFree(temp_);
    }
    CubSum(const CubSum&) = delete;
    CubSum& operator=(const CubSum&) = delete;

    void run(size_t n) {
        size_t need = 0;
        call(nullptr, need, n);
        if (need > bytes_) {
            if (temp_) CUDA_CHECK(cudaFree(temp_));
            CUDA_CHECK(cudaMalloc(&temp_, need));
            bytes_ = need;
        }
        size_t bytes = bytes_;
        call(temp_, bytes, n);
    }

private:
    void call(void* temp, size_t& bytes, size_t n) {
        const int items = static_cast<int>(n);
        if constexpr (std::is_same_v<T, __half>) {
            auto it = thrust::make_transform_iterator(in_, HalfToFloat{});
            CUDA_CHECK(cub::DeviceReduce::Sum(temp, bytes, it, out_, items, stream_));
        } else {
            CUDA_CHECK(cub::DeviceReduce::Sum(temp, bytes, in_, out_, items, stream_));
        }
    }
    const T* in_;
    AccT* out_;
    cudaStream_t stream_;
    void* temp_ = nullptr;
    size_t bytes_ = 0;
};

// Plain 16-byte-per-thread copy. Its bandwidth (read + write) is a realistic
// ceiling for what a memory-bound kernel can reach on this card.
__global__ void copy_kernel(const uint4* __restrict__ in, uint4* __restrict__ out, size_t n_vec) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += stride) out[i] = in[i];
}

std::string human_count(size_t n) {
    char buf[32];
    if (n >= (size_t(1) << 20) && n % (size_t(1) << 20) == 0)
        std::snprintf(buf, sizeof(buf), "%zuM", n >> 20);
    else if (n >= 1024 && n % 1024 == 0)
        std::snprintf(buf, sizeof(buf), "%zuK", n >> 10);
    else
        std::snprintf(buf, sizeof(buf), "%zu", n);
    return buf;
}

void write_device_json(const DeviceInfo& d, double peak) {
    std::filesystem::create_directories("results");
    std::ofstream f("results/device.json");
    f << "{\n"
      << "  \"name\": \"" << d.name << "\",\n"
      << "  \"compute_capability\": \"" << d.cc_major << "." << d.cc_minor << "\",\n"
      << "  \"sm_count\": " << d.sm_count << ",\n"
      << "  \"l2_bytes\": " << d.l2_bytes << ",\n"
      << "  \"mem_clock_khz\": " << d.mem_clock_khz << ",\n"
      << "  \"bus_width_bits\": " << d.bus_width_bits << ",\n"
      << "  \"peak_bw_gbs\": " << peak << ",\n"
      << "  \"cuda_runtime\": " << d.runtime_version << ",\n"
      << "  \"cuda_driver\": " << d.driver_version << "\n"
      << "}\n";
}

// ---------------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------------
struct Row {
    std::string kernel, name;
    Timing t;
    double gbps = 0, pct_peak = 0, pct_cub = 0;
    double result = 0, rel_err = 0;
    bool checked = false, ok = true;
};

template <typename T>
int run_benchmark(const Options& o, const DeviceInfo& dev) {
    using AccT = accum_t<T>;
    const double peak = o.peak_override > 0 ? o.peak_override : dev.peak_bw_gbs;
    const size_t max_n = *std::max_element(o.sizes.begin(), o.sizes.end());
    if (max_n > static_cast<size_t>(INT_MAX)) {
        std::fprintf(stderr, "sizes above %d elements are not supported (CUB is called with int counts)\n", INT_MAX);
        return EXIT_FAILURE;
    }
    const int max_grid = dev.sm_count * std::max(1, dev.max_threads_per_sm / kBlock);

    std::printf("GPU %d: %s (sm_%d%d), %d SMs, L2 %.1f MB, %.1f GB\n", dev.id, dev.name.c_str(), dev.cc_major,
                dev.cc_minor, dev.sm_count, dev.l2_bytes / 1048576.0, dev.total_mem / 1073741824.0);
    std::printf("Peak DRAM bandwidth: %.1f GB/s (%s)\n", peak,
                o.peak_override > 0 ? "--peak-gbs" : "2 x memory clock x bus width, from the driver");
    std::printf("CUDA runtime %d.%d, driver %d.%d | dtype %s | block %d, grid-stride grid %d | warmup %d, iters %d | %s\n",
                dev.runtime_version / 1000, (dev.runtime_version % 1000) / 10, dev.driver_version / 1000,
                (dev.driver_version % 1000) / 10, type_name<T>(), kBlock, max_grid, o.warmup, o.iters,
                o.flush ? "L2 flushed before every timed run" : "L2 not flushed");

    // Host data and the double-precision reference for every requested size.
    std::printf("Generating %zu values...\n", max_n);
    std::vector<T> h(max_n);
    for (size_t i = 0; i < max_n; ++i) h[i] = make_value<T>(i);
    std::vector<size_t> sorted = o.sizes;
    std::sort(sorted.begin(), sorted.end());
    std::vector<double> refs(sorted.size());
    {
        double acc = 0;
        size_t pos = 0;
        for (size_t k = 0; k < sorted.size(); ++k) {
            for (; pos < sorted[k]; ++pos) acc += to_double(h[pos]);
            refs[k] = acc;
        }
    }
    auto ref_for = [&](size_t n) { return refs[std::lower_bound(sorted.begin(), sorted.end(), n) - sorted.begin()]; };

    T* d_in = nullptr;
    T* d_copy = nullptr;
    AccT *buf_a = nullptr, *buf_b = nullptr, *d_cub_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, max_n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), max_n * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&buf_a, partials_capacity(max_n) * sizeof(AccT)));
    CUDA_CHECK(cudaMalloc(&buf_b, partials_capacity(max_n) * sizeof(AccT)));
    CUDA_CHECK(cudaMalloc(&d_cub_out, sizeof(AccT)));
    if (o.copy) CUDA_CHECK(cudaMalloc(&d_copy, max_n * sizeof(T)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    L2Flusher flusher(o.flush ? static_cast<size_t>(dev.l2_bytes) : 0);
    L2Flusher* fl = o.flush ? &flusher : nullptr;
    CubSum<T> cub_sum(d_in, d_cub_out, stream);

    std::ofstream csv;
    if (!o.profile) {
        const auto parent = std::filesystem::path(o.csv).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        csv.open(o.csv);
        csv << "dtype,n,bytes,kernel,name,mean_ms,median_ms,min_ms,gbps,pct_of_peak,pct_of_cub,result,reference,"
               "rel_error,passed\n";
        write_device_json(dev, peak);
    }

    int failures = 0;
    for (size_t n : o.sizes) {
        const double ref = ref_for(n);
        const double bytes = static_cast<double>(n) * sizeof(T);
        std::vector<Row> rows;

        auto measure = [&](Row& r, auto&& run_once, auto&& read_result) {
            if (o.check) {
                run_once();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaGetLastError());
                r.result = read_result();
                r.checked = true;
                r.ok = result_ok<T>(r.result, ref, &r.rel_err);
                if (!r.ok) ++failures;
            }
            r.t = time_gpu(run_once, o.warmup, o.iters, stream, fl);
            r.gbps = bytes / (r.t.mean_ms * 1e6);
        };
        auto read_acc = [&](const AccT* d_ptr) {
            AccT v{};
            CUDA_CHECK(cudaMemcpy(&v, d_ptr, sizeof(AccT), cudaMemcpyDeviceToHost));
            return static_cast<double>(v);
        };

        for (int v : o.versions) {
            Row r;
            r.kernel = kVersions[v].id;
            r.name = kVersions[v].name;
            AccT* d_res = nullptr;
            measure(
                r, [&] { d_res = reduce_sum<T>(v, d_in, n, buf_a, buf_b, max_grid, stream); },
                [&] { return read_acc(d_res); });
            rows.push_back(r);
        }
        double cub_gbps = 0;
        if (o.cub) {
            Row r;
            r.kernel = "cub";
            r.name = "cub::DeviceReduce::Sum";
            measure(r, [&] { cub_sum.run(n); }, [&] { return read_acc(d_cub_out); });
            cub_gbps = r.gbps;
            rows.push_back(r);
        }
        if (o.copy) {
            Row r;
            r.kernel = "copy";
            r.name = "copy kernel (read + write)";
            const size_t n_vec = n * sizeof(T) / sizeof(uint4);
            const int grid = static_cast<int>(std::max<size_t>(1, std::min<size_t>((n_vec + kBlock - 1) / kBlock, 4 * size_t(max_grid))));
            r.t = time_gpu(
                [&] {
                    copy_kernel<<<grid, kBlock, 0, stream>>>(reinterpret_cast<const uint4*>(d_in),
                                                             reinterpret_cast<uint4*>(d_copy), n_vec);
                },
                o.warmup, o.iters, stream, fl);
            r.gbps = 2.0 * n_vec * sizeof(uint4) / (r.t.mean_ms * 1e6);
            rows.push_back(r);
        }
        if (o.profile) continue;

        std::printf("\nn = %s (%zu elements, %.1f MB of %s)\n", human_count(n).c_str(), n, bytes / 1048576.0, type_name<T>());
        std::printf("  %-4s %-30s %10s %9s %8s %8s  %s\n", "", "kernel", "mean ms", "GB/s", "% peak", "% CUB", "check");
        for (auto& r : rows) {
            r.pct_peak = 100.0 * r.gbps / peak;
            r.pct_cub = cub_gbps > 0 ? 100.0 * r.gbps / cub_gbps : 0;
            char check[64] = "-";
            if (r.checked) {
                if constexpr (std::is_same_v<T, int>)
                    std::snprintf(check, sizeof(check), "%s", r.ok ? "ok (exact)" : "FAILED");
                else
                    std::snprintf(check, sizeof(check), "%s (rel err %.1e)", r.ok ? "ok" : "FAILED", r.rel_err);
            }
            char cub_col[16] = "-";
            if (cub_gbps > 0 && r.kernel != "copy") std::snprintf(cub_col, sizeof(cub_col), "%.1f%%", r.pct_cub);
            std::printf("  %-4s %-30s %10.4f %9.1f %7.1f%% %8s  %s\n", r.kernel.c_str(), r.name.c_str(), r.t.mean_ms,
                        r.gbps, r.pct_peak, cub_col, check);
            csv << type_name<T>() << ',' << n << ',' << static_cast<size_t>(bytes) << ',' << r.kernel << ",\"" << r.name
                << "\"," << r.t.mean_ms << ',' << r.t.median_ms << ',' << r.t.min_ms << ',' << r.gbps << ','
                << r.pct_peak << ',' << (r.kernel == "copy" ? 0.0 : r.pct_cub) << ',';
            if (r.checked)
                csv << r.result << ',' << ref << ',' << r.rel_err << ',' << (r.ok ? 1 : 0) << '\n';
            else
                csv << ",,,\n";
        }
    }
    if (!o.profile) std::printf("\nWrote %s\n", o.csv.c_str());

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(buf_a));
    CUDA_CHECK(cudaFree(buf_b));
    CUDA_CHECK(cudaFree(d_cub_out));
    if (d_copy) CUDA_CHECK(cudaFree(d_copy));
    if (failures) std::printf("%d correctness check(s) FAILED\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

// ---------------------------------------------------------------------------------
// Correctness sweep: sizes around powers of two, block sizes and vector widths.
// ---------------------------------------------------------------------------------
template <typename T>
int run_tests(const DeviceInfo& dev) {
    using AccT = accum_t<T>;
    const std::vector<size_t> sizes = {1,    2,    3,    4,     5,     7,     8,     9,      31,      32,
                                       33,   63,   64,   65,    255,   256,   257,   511,    512,     513,
                                       1000, 1023, 1024, 1025,  2047,  2049,  4095,  4097,   65535,   65537,
                                       (size_t(1) << 20) + 3, (size_t(1) << 22) - 1, 10000019};
    const size_t max_n = *std::max_element(sizes.begin(), sizes.end());
    const int max_grid = dev.sm_count * std::max(1, dev.max_threads_per_sm / kBlock);

    std::vector<T> h(max_n);
    for (size_t i = 0; i < max_n; ++i) h[i] = make_value<T>(i);
    T* d_in = nullptr;
    AccT *buf_a = nullptr, *buf_b = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, max_n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), max_n * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&buf_a, partials_capacity(max_n) * sizeof(AccT)));
    CUDA_CHECK(cudaMalloc(&buf_b, partials_capacity(max_n) * sizeof(AccT)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(AccT)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CubSum<T> cub_sum(d_in, d_out, stream);

    int failures = 0, checks = 0;
    double ref = 0;
    size_t pos = 0;
    for (size_t n : sizes) {
        for (; pos < n; ++pos) ref += to_double(h[pos]);
        for (int v = -1; v < kNumVersions; ++v) {  // -1 = CUB
            const AccT* d_res = d_out;
            if (v < 0)
                cub_sum.run(n);
            else
                d_res = reduce_sum<T>(v, d_in, n, buf_a, buf_b, max_grid, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGetLastError());
            AccT got{};
            CUDA_CHECK(cudaMemcpy(&got, d_res, sizeof(AccT), cudaMemcpyDeviceToHost));
            double rel = 0;
            ++checks;
            if (!result_ok<T>(static_cast<double>(got), ref, &rel)) {
                ++failures;
                std::printf("  FAIL %-5s %-4s n=%zu got=%.9g ref=%.9g rel=%.2e\n", type_name<T>(),
                            v < 0 ? "cub" : kVersions[v].id, n, static_cast<double>(got), ref, rel);
            }
        }
    }
    std::printf("%-5s: %d checks (%zu sizes x %d versions + CUB), %s\n", type_name<T>(), checks, sizes.size(),
                kNumVersions, failures ? "FAILURES above" : "all passed");
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(buf_a));
    CUDA_CHECK(cudaFree(buf_b));
    CUDA_CHECK(cudaFree(d_out));
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    const Options o = parse_args(argc, argv);
    const DeviceInfo dev = query_device(0);
    if (o.test) {
        std::printf("Correctness sweep on %s\n", dev.name.c_str());
        int f = run_tests<float>(dev) + run_tests<int>(dev) + run_tests<__half>(dev);
        return f ? EXIT_FAILURE : EXIT_SUCCESS;
    }
    if (o.dtype == "int") return run_benchmark<int>(o, dev);
    if (o.dtype == "half") return run_benchmark<__half>(o, dev);
    return run_benchmark<float>(o, dev);
}
