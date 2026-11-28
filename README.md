# CUDA Parallel Reduction

A sum reduction in CUDA, optimized one change at a time from a naive shared-memory tree to a vectorized grid-stride kernel. Every version is checked against a CPU reference, timed with CUDA events, profiled with Nsight Compute, and compared with `cub::DeviceReduce::Sum` and with the bandwidth a plain copy kernel reaches on the same GPU.

A reduction does almost no math per byte, so the only thing that matters is how close it gets to DRAM bandwidth. That makes it a good first kernel for the measure, change, re-measure loop.

## Results

<!-- RESULTS:START -->
Measured on an NVIDIA GeForce RTX 5070 (driver 621.24, CUDA 13.2, Windows 11) in a full benchmark run on 2026-11-27.

| What | Result |
|---|---|
| Best version (v7), 256M floats | 615 GB/s, 91.4% of peak memory bandwidth |
| v7 vs `cub::DeviceReduce` | 100.2% of CUB's throughput |
| Plain copy kernel (bandwidth reference) | 563 GB/s, 83.7% of peak |
| Correctness | all 8 versions checked at 256M elements |
<!-- RESULTS:END -->

## The versions

All kernels use 256-thread blocks and are templated on the element type (`float`, `int`, `__half`; half is summed in float). Each version changes one thing from the one before it.

| Version | Change | Why it should be faster | Where to see it in Nsight Compute |
|---|---|---|---|
| v0 | Shared-memory tree, `if (tid % (2*stride) == 0)` | Baseline. Active and idle threads are mixed inside every warp, and `%` is an integer division. | Low active threads per warp, high instruction count |
| v1 | Strided index `idx = 2*stride*tid` | Active threads are now contiguous, so whole warps skip instead of diverging. | Active threads per warp goes up, but shared memory bank conflicts appear |
| v2 | Sequential addressing, `s[tid] += s[tid + stride]` | No divergence inside full warps and no bank conflicts. | Bank conflicts drop to about zero |
| v3 | First add during load | In v2 half the threads idle from the first step. Each thread now adds two elements while loading, so half as many blocks do the same work. | Duration and instruction count drop, DRAM throughput rises |
| v4 | Warp shuffle tail | The last 6 tree steps run in one warp with `__shfl_down_sync`: no shared memory and no block-wide barriers. | Fewer `barrier` stalls |
| v5 | Grid-stride loop | One wave of blocks (SMs x resident blocks). Each thread accumulates thousands of elements in a register, so the tree runs once per block instead of once per 512 elements. | Stalls shift to `long_scoreboard` (waiting on DRAM), which is where a memory-bound kernel should end up |
| v6 | 16-byte loads (`float4`, `int4`, 8 halves) | A quarter of the load instructions for the same bytes and more bytes in flight per thread. | DRAM throughput close to the copy kernel |
| v7 | Four independent 16-byte loads per iteration | Four requests in flight per thread before the first add, about the tile shape CUB uses. | Small or no gain if v6 already saturates DRAM |

After v5 the kernel is limited by DRAM, not by instructions, so the remaining steps are about keeping enough loads in flight. `cuobjdump -sass` on the `sm_120` build (CUDA 13.5) shows v6 and v7 compiling to 128-bit loads (`LDG.E.128`) for all three types, while v5 issues one 32-bit or 16-bit load per element. The half path unpacks each 16-byte vector with `__ushort_as_half` so the load stays a single 128-bit instruction.

## How it is measured

- **Full reduction on the GPU.** Each kernel writes one partial sum per block. The same kernel then runs on the partials until one value is left, so every version produces a final sum on the device like CUB does. No atomics, so results are deterministic.
- **Timing.** CUDA events around every run, after 10 warmup runs, mean of 100 runs (median and min are in the CSV). Partial-sum passes are included in the time.
- **Cold L2.** Recent GeForce cards have tens of MB of L2, enough to hold millions of floats, so small inputs would be served from cache. The benchmark reads the L2 size from the driver and writes a buffer twice that size before every timed run (outside the timed region). `--no-flush` turns this off.
- **Bandwidth** is bytes read divided by time. The copy kernel counts read plus write. "% of peak" uses the theoretical number computed from what the driver reports (2 x memory clock x bus width); the results section shows the value for the GPU that ran it.
- **Correctness.** The input is deterministic, values in [0, 1) for float and half and [0, 8) for int. The reference is summed in double on the CPU. Float and half results must be within 1e-5 relative error, since float sums depend on the order of the additions. The error each version actually has is in the CSV. Int sums must match exactly, which catches off-by-one indexing that a float tolerance could hide.
- **Any size.** Kernels guard every load and the vector kernels handle the leftover elements with a scalar tail loop. `reduce_bench --test` checks 33 sizes from 1 to about 10M (around every power-of-two boundary the kernels care about, plus a few odd sizes) for every version, CUB, and all three types.

## Reproduce

Needs an NVIDIA GPU, the CUDA Toolkit (12.8 or newer for RTX 50-series / `sm_120`), CMake 3.24+, and Python 3 with matplotlib for the charts. Nsight Compute ships with the toolkit.

**Linux**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/reduce_bench --test                # correctness sweep
./build/reduce_bench                       # float, 1M to 256M elements
./build/reduce_bench --dtype half          # optional: half and int
./build/reduce_bench --dtype int
sudo env "PATH=$PATH" python3 scripts/profile.py   # Nsight Compute, see note below
python3 scripts/make_report.py             # charts + README tables
```

**Windows** (Visual Studio 2022 Build Tools with the C++ workload, from a *Developer PowerShell for VS 2022*)

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120   # 120 = RTX 50, 89 = RTX 40, 86 = RTX 30
cmake --build build
.\build\reduce_bench.exe --test
.\build\reduce_bench.exe
.\build\reduce_bench.exe --dtype half
.\build\reduce_bench.exe --dtype int
python scripts\profile.py                  # from an admin terminal, see note below
python scripts\make_report.py
```

The Ninja generator avoids needing the CUDA Visual Studio integration; `-G "Visual Studio 17 2022"` also works if CUDA was installed after Visual Studio (the binary is then in `build\Release\`).

Without `-DCMAKE_CUDA_ARCHITECTURES`, the build targets the GPU in the machine (`native`, CMake 3.24+).

**Nsight Compute permissions.** Reading GPU performance counters needs admin rights by default. On Windows, either run the terminal as administrator or enable *Allow access to the GPU performance counters to all users* in NVIDIA Control Panel (Desktop menu > Enable Developer Settings, then Developer > Manage GPU Performance Counters). On Linux, run with `sudo` or set `NVreg_RestrictProfilingToAdminUsers=0` for the nvidia module.

`scripts/profile.py` profiles each kernel's main pass at 64M elements with `--set full` and saves the reports to `results/ncu/`, which open in the Nsight Compute GUI. Pass `--size 256M` or `--dtype half` to change the run.

Useful options for `reduce_bench`: `--sizes 16M,256M`, `--versions 5,6,7`, `--iters 200`, `--no-flush`, `--peak-gbs 896`, `--csv path`. `--help` lists all of them.

## Layout

```
src/reduce_kernels.cuh   the eight kernels and the warp/block helpers
src/reduce.cuh           grid sizes and the multi-pass driver
src/main.cu              benchmark, CUB and copy baselines, correctness sweep
src/common.cuh           error checks, device query, L2 flush, event timing
scripts/profile.py       runs Nsight Compute per kernel and summarizes the metrics
scripts/make_report.py   charts and README tables from the CSV results
results/                 CSV output (benchmark and Nsight Compute summary)
docs/                    charts
```

## Next steps

- Single-pass version: the last block to finish (tracked with an atomic counter and `__threadfence()`) reduces the partials, removing the second launch. It matters at small sizes, where launch overhead is a large share of the time.
- Tune block size and loads in flight per GPU instead of fixing them at 256 threads and 4 loads.
- Try `cub::BlockReduce` inside v7 to see how much the hand-written block reduction costs.

## References

- Mark Harris, *Optimizing Parallel Reduction in CUDA* (NVIDIA), the classic sequence of reduction kernels that v0 to v4 follow.
- NVIDIA CUB documentation for `cub::DeviceReduce`.
- Nsight Compute Kernel Profiling Guide for the metric definitions.

## License

MIT
