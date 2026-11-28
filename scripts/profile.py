#!/usr/bin/env python3
"""Profile every reduction kernel with Nsight Compute and summarize the numbers.

    python scripts/profile.py                       # float, 64M elements, v0-v7 + CUB
    python scripts/profile.py --dtype half --size 256M
    python scripts/profile.py --summarize-only      # re-read reports already in results/ncu/

Writes one .ncu-rep per kernel to results/ncu/ (open them in the Nsight Compute GUI)
and a summary table to results/ncu_<dtype>.csv, which make_report.py picks up.

Nsight Compute needs access to the GPU performance counters:
  Windows: run from an administrator terminal, or enable "Allow access to the GPU
           performance counters to all users" in NVIDIA Control Panel > Developer.
  Linux:   run with sudo, or set the nvidia module option
           NVreg_RestrictProfilingToAdminUsers=0.
"""
import argparse
import csv
import glob
import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNELS = {f"v{i}": f"regex:reduce_v{i}_" for i in range(8)}
KERNELS["cub"] = "regex:DeviceReduceKernel"

# Metric name -> column in the summary. These are standard Nsight Compute metric
# names; anything a given ncu version does not report is left blank.
METRICS = {
    "gpu__time_duration.sum": "duration_us",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "memory_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "launch__registers_per_thread": "registers",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": "smem_bank_conflicts_ld",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": "smem_bank_conflicts_st",
    "smsp__thread_inst_executed_per_inst_executed.ratio": "active_threads_per_warp",
    "smsp__inst_executed.sum": "instructions",
    "dram__bytes_read.sum": "dram_bytes_read",
}
STALL = re.compile(r"^smsp__average_warps?_issue_stalled_(\w+?)_per_issue_active\.ratio$")
COLUMNS = ["kernel"] + list(METRICS.values()) + ["top_stall", "top_stall_cycles", "second_stall", "second_stall_cycles"]


def find_exe(arg):
    if arg:
        return Path(arg)
    for c in ["build/reduce_bench", "build/Release/reduce_bench.exe", "build/reduce_bench.exe",
              "build/RelWithDebInfo/reduce_bench.exe", "build/Debug/reduce_bench.exe"]:
        if (ROOT / c).exists():
            return ROOT / c
    sys.exit("reduce_bench not found under build/. Build it first or pass --exe.")


def _version_key(path):
    return [int(x) for x in re.findall(r"\d+", str(path))]


def find_ncu(arg):
    """ncu from --ncu, PATH, or the usual install folders (newest version first)."""
    if arg:
        return arg
    found = shutil.which("ncu") or shutil.which("ncu.bat")
    if found:
        return found
    candidates = []
    if sys.platform == "win32":
        for base in {os.environ.get("ProgramFiles", r"C:\Program Files"), r"C:\Program Files"}:
            candidates += glob.glob(os.path.join(base, "NVIDIA Corporation", "Nsight Compute *", "ncu.bat"))
        cuda = os.environ.get("CUDA_PATH")
        if cuda:
            candidates.append(os.path.join(cuda, "bin", "ncu.bat"))
    else:
        candidates += glob.glob("/usr/local/cuda*/bin/ncu") + glob.glob("/opt/nvidia/nsight-compute/*/ncu")
    for c in sorted((c for c in candidates if os.path.exists(c)), key=_version_key, reverse=True):
        return c
    sys.exit("ncu not found. Install Nsight Compute (it ships with the CUDA Toolkit), add it to PATH, or pass --ncu.")


def to_float(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def read_report(ncu, rep):
    """Return {metric_name: value} for the first kernel in a .ncu-rep file."""
    out = subprocess.run([ncu, "--import", str(rep), "--csv", "--page", "raw", "--print-units", "base"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr)
        return {}
    rows = list(csv.reader(io.StringIO(out.stdout)))
    header = next((r for r in rows if "ID" in r and len(r) > 5), None)
    if header is None:
        return {}
    data = [r for r in rows if len(r) == len(header) and r[header.index("ID")].strip().isdigit()]
    if not data:
        return {}
    return dict(zip(header, data[0]))


def summarize(ncu, rep, kernel):
    raw = read_report(ncu, rep)
    row = {"kernel": kernel}
    for metric, col in METRICS.items():
        v = to_float(raw.get(metric))
        if v is not None and col == "duration_us":
            v /= 1000.0  # base unit is ns
        row[col] = v
    stalls = []
    for name, val in raw.items():
        m = STALL.match(name)
        v = to_float(val)
        if m and v is not None and m.group(1) != "selected":
            stalls.append((v, m.group(1)))
    stalls.sort(reverse=True)
    for i, key in enumerate(["top_stall", "second_stall"]):
        row[key] = stalls[i][1] if len(stalls) > i else ""
        row[key + "_cycles"] = stalls[i][0] if len(stalls) > i else None
    return row


def fmt(v, nd=1):
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:,.{nd}f}" if abs(v) < 1e6 else f"{v:,.0f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", default="float", choices=["float", "int", "half"])
    ap.add_argument("--size", default="64M", help="elements per run (default 64M, well above the 48 MB L2)")
    ap.add_argument("--kernels", default=",".join(KERNELS), help="comma list, e.g. v2,v3,cub")
    ap.add_argument("--exe", help="path to reduce_bench")
    ap.add_argument("--ncu", help="path to ncu")
    ap.add_argument("--set", default="full", help="ncu section set (default full)")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    ncu = find_ncu(args.ncu)
    out_dir = ROOT / "results" / "ncu"
    out_dir.mkdir(parents=True, exist_ok=True)
    kernels = [k.strip() for k in args.kernels.split(",") if k.strip()]

    if not args.summarize_only:
        exe = find_exe(args.exe)
        for k in kernels:
            rep = out_dir / f"{args.dtype}_{k}"
            versions = ["--versions", "none"] if k == "cub" else ["--versions", k[1:], "--no-cub"]
            cmd = [ncu, "--set", args.set, "-k", KERNELS[k], "-c", "1", "-f", "-o", str(rep),
                   str(exe), "--profile", "--dtype", args.dtype, "--sizes", args.size] + versions
            print(">", " ".join(cmd), flush=True)
            res = subprocess.run(cmd)
            if res.returncode != 0:
                sys.exit(f"ncu failed for {k} (exit {res.returncode}). See the note on counter permissions in --help.")

    rows = []
    for k in kernels:
        rep = out_dir / f"{args.dtype}_{k}.ncu-rep"
        if rep.exists():
            rows.append(summarize(ncu, rep, k))
        else:
            print(f"missing {rep}, skipped")
    if not rows:
        sys.exit("no reports to summarize")

    out_csv = ROOT / "results" / f"ncu_{args.dtype}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in COLUMNS})

    print(f"\nWrote {out_csv}\n")
    print("| kernel | time (us) | DRAM % | occupancy % | regs | bank conflicts | threads/warp inst | top stall |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        bc = sum(v for v in (r["smem_bank_conflicts_ld"], r["smem_bank_conflicts_st"]) if v is not None)
        print(f"| {r['kernel']} | {fmt(r['duration_us'])} | {fmt(r['dram_pct'])} | {fmt(r['achieved_occupancy_pct'])} "
              f"| {fmt(r['registers'], 0)} | {fmt(float(bc), 0)} | {fmt(r['active_threads_per_warp'])} "
              f"| {r['top_stall'] or '-'} ({fmt(r['top_stall_cycles'])}) |")


if __name__ == "__main__":
    main()
